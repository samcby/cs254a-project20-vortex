#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
out=$(realpath -m "${1:-$here/results}")
work=${PROJECT20_WORK_ROOT:-$HOME/cs254a/project20}
build="$work/kmu-placement-v3/vortex/build32-unified-tile-stream"
apps="$build/tests/regression"
old="$apps/tile-stream-r56"
new="$apps/tile-stream-r56-rtl"
mkdir -p "$new/source"
cd "$old"
sha256sum --check "$here/../../../../unified_evaluation/tile_stream/dense/results/kernel.sha256"
cp "$old/Makefile" "$new/"
cp "$build/tile-stream-source-r56"/{main.cpp,common.h,post.h} "$new/source/"
# Export the two observer aliases after the host learns its physical buffer address.
python3 - "$new/source/main.cpp" <<'PY'
from pathlib import Path
import sys
path = Path(sys.argv[1])
text = path.read_text()
match = 'setenv("TILE_Y_WORDS", std::to_string(size_c).c_str(), 1))'
assert text.count(match) == 1
path.write_text(text.replace(match, '''setenv("TILE_Y_WORDS", std::to_string(size_c).c_str(), 1) ||
      setenv("P20_OBS_Y", std::to_string(arg.Y_addr).c_str(), 1) ||
      setenv("P20_OBS_TILES", std::to_string(count).c_str(), 1))'''))
PY
export CONFIGS="$(cat "$here/../../../../cross_core_queue/results/bypass/config.txt") -DVX_CFG_ISSUE_WIDTH=4 -DVX_CFG_EXT_TCU_ENABLE -DVX_CFG_TCU_WGMMA_ENABLE -DVX_CFG_EXT_DXA_ENABLE -DWGMMA_NRC=16 -DVX_CFG_NUM_ALU_BLOCKS=1 -DVX_CFG_NUM_LSU_BLOCKS=1 -DVX_CFG_NUM_FPU_BLOCKS=1 -DITYPE=fp16 -DOTYPE=fp32 -DPERF_ENABLE"
unset MAKEFLAGS MFLAGS DEBUG PERF
make -s -C "$new" --old-file="$build/sw/runtime/libvortex.so" SRC_DIR="$new/source" unified_eval
cmp "$old/config.stamp" "$new/config.stamp"
cp "$old/kernel.vxbin" "$new/"
cd "$new"
sha256sum --check "$here/../../../../unified_evaluation/tile_stream/dense/results/kernel.sha256"
mkdir -p "$out"
gzip -nc "$old/kernel.dump" > "$out/kernel.dump.gz"
