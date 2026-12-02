#!/usr/bin/env bash
set -euo pipefail
here=$1 src=$2 build=$3 out=$4
exp="$here/tile_stream"
if [[ ${TILE_STREAM_SERIES:-coarse} == partition ]]; then
  exec bash "$exp/post_partition/run.sh" "$@"
fi
rounds=${TILE_STREAM_ROUNDS-56}
case "$rounds" in 48|56|64) ;; *) echo "Unsupported POST_ROUNDS: $rounds" >&2; exit 2 ;; esac
overlay="$build/tile-stream-source-r$rounds"
app="$build/tests/regression/tile-stream-r$rounds"
if [[ -n ${PRODUCER_FMAS:-} ]]; then
  case "$rounds:$PRODUCER_FMAS" in 64:0|64:4|64:8|64:16) ;; *) exit 2 ;; esac
  overlay="$overlay-p$PRODUCER_FMAS"
  app="$app-p$PRODUCER_FMAS"
fi
stock="$src/build32-spatial-gemm"
mkdir -p "$overlay" "$app"
cp "$here"/unified_eval/{main.cpp,kernel.cpp,common.h} "$here/stage_balance/post.h" "$overlay/"
(cd "$overlay" && patch -s -p1 < "$here/stage_balance/balance.patch" && patch -s -p1 < "$here/stage_balance/wide.patch")
python3 "$exp/prepare_host.py" "$overlay/main.cpp"
if [[ -n ${PRODUCER_FMAS:-} ]]; then
  python3 "$exp/post_partition/partition.py" "$overlay" "$PRODUCER_FMAS"
fi
if [[ ${TILE_STREAM_SERIES:-coarse} == mapping_compare ]]; then
  python3 "$exp/mapping_compare/prepare.py" "$overlay"
fi
sed -e "s|^SRC_DIR := .*|SRC_DIR := $overlay|" \
    -e "/^include ..\/common.mk/i VX_CFLAGS += -DPOST_ROUNDS=$rounds\nCXXFLAGS += -DPOST_ROUNDS=$rounds" \
    "$here/unified_eval/Makefile" > "$app/Makefile"
make -s -C "$app"
(cd "$app" && sha256sum kernel.vxbin) > "$out/kernel.sha256"
if [[ -z ${PRODUCER_FMAS:-} ]]; then
  cmp "$out/kernel.sha256" "$here/stage_balance/wide/r$rounds.sha256"
fi
python3 "$src/ci/gen_config.py" --config "$src/VX_config.toml" --cflags "$CONFIGS -DVX_CFG_XLEN=32" > "$out/effective.txt"
cmp "$out/effective.txt" "$here/stage_balance/wide/effective.txt"
if [[ ! -f "$stock/sw/runtime/libvortex-simx.so" ]]; then
  bash "$here/run.sh" stock "$out" prepare
fi
case "${TILE_STREAM_SERIES:-coarse}" in
  coarse) sizes=(16 32 64 128) ;;
  dense) sizes=({64..128..4}) ;;
  point) sizes=(128) ;;
  mapping_compare) sizes=(96 100 128) ;;
  *) echo "Unknown tile stream series" >&2; exit 2 ;;
esac
python3 "$exp/sweep.py" "$app" "$stock" "$build" "$out" "${sizes[@]}"
if [[ ${TILE_STREAM_SERIES:-coarse} == mapping_compare ]]; then
  python3 "$exp/mapping_compare/analyze.py" "$out"
  exec python3 "$exp/mapping_compare/waits.py" "$out"
fi
python3 "$exp/analyze.py" "$out" "${sizes[@]}"
if [[ ${TILE_STREAM_SERIES:-coarse} == dense ]]; then
  python3 "$exp/dense/compare.py" "$out"
fi
