#!/usr/bin/env bash
set -euo pipefail
here=$1 src=$2 build=$3 out=$4
exp="$here/tile_stream"
export TILE_STREAM_ROUNDS=64
for scheme in original p0 p4 p8 p16; do
  target="$out/$scheme"
  mkdir -p "$target"
  case "$scheme" in
    original) unset PRODUCER_FMAS ;;
    *) export PRODUCER_FMAS=${scheme#p} ;;
  esac
  TILE_STREAM_SERIES=point bash "$exp/run_cases.sh" "$here" "$src" "$build" "$target"
done
winner=$(python3 "$exp/post_partition/compare.py" "$out")
if [[ "$winner" != none ]]; then
  export PRODUCER_FMAS=${winner#p}
  mkdir -p "$out/dense-$winner"
  TILE_STREAM_SERIES=dense bash "$exp/run_cases.sh" "$here" "$src" "$build" "$out/dense-$winner"
  python3 "$exp/post_partition/compare.py" "$out" --dense
fi

