#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
out=${1:-$here}
mkdir -p "$out"
out=$(realpath "$out")
for rounds in 48 64; do
  TILE_STREAM_ROUNDS=$rounds TILE_STREAM_SERIES=dense bash "$root/run.sh" tile_stream "$out/r$rounds"
done
python3 "$here/compare_rounds.py" "$out"
