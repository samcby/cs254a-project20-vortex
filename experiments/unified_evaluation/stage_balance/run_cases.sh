#!/usr/bin/env bash
set -euo pipefail
here=$1 src=$2 build=$3 out=$4
exp="$here/stage_balance"
series=${BALANCE_SERIES:-base}
rounds_list=(0 1 4 8 16 32 64)
if [[ "$series" == wide ]]; then rounds_list=(0 4 8 12 16 24 32 40 48 56 64 80 96 128); fi
if [[ "$series" == fine ]]; then rounds_list=(9 10 11 13 14 15 46 47 {49..55} {57..63}); fi
overlay="$build/stage-balance-source-$series"
mkdir -p "$overlay"
cp "$here"/unified_eval/{main.cpp,kernel.cpp,common.h} "$exp/post.h" "$overlay/"
(cd "$overlay" && patch -s -p1 < "$exp/balance.patch")
if [[ "$series" != base ]]; then (cd "$overlay" && patch -s -p1 < "$exp/wide.patch"); fi
python3 "$src/ci/gen_config.py" --config "$src/VX_config.toml" --cflags "$CONFIGS -DVX_CFG_XLEN=32" > "$out/effective.txt"
cmp "$out/effective.txt" "$here/results/stock/effective.txt"
export VORTEX_DRIVER=simx LD_LIBRARY_PATH="$build/sw/runtime:${LD_LIBRARY_PATH:-}"
for rounds in "${rounds_list[@]}"; do
  app="$build/tests/regression/balance-$series-r$rounds"
  mkdir -p "$app"
  sed -e "s|^SRC_DIR := .*|SRC_DIR := $overlay|" \
      -e "/^include ..\/common.mk/i VX_CFLAGS += -DPOST_ROUNDS=$rounds\nCXXFLAGS += -DPOST_ROUNDS=$rounds" \
      "$here/unified_eval/Makefile" > "$app/Makefile"
  make -s -C "$app"
  (cd "$app" && sha256sum kernel.vxbin) > "$out/r$rounds.sha256"
done
exec python3 "$exp/sweep.py" "$build" "$out" "$series" "${rounds_list[@]}"

