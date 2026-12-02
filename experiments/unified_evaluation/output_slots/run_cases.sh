#!/usr/bin/env bash
# Called from run.sh after configuring the dedicated instrumented simulator.
set -euo pipefail
here=$1 build=$2 src=$3 out=$4
sizes=(64 256)
if [[ ${5:-} == step_cost ]]; then sizes=(256); fi
export VORTEX_DRIVER=simx
export LD_LIBRARY_PATH="$build/sw/runtime:${LD_LIBRARY_PATH:-}"
python3 "$src/ci/gen_config.py" --config "$src/VX_config.toml" --cflags "$CONFIGS -DVX_CFG_XLEN=32" > "$out/effective.txt"
cmp "$out/effective.txt" "$here/results/observed/effective.txt"
for slots in 1 2; do
  app="$build/tests/regression/unified_eval"
  if [[ "$slots" == 1 ]]; then
    make -s -C "$app"
  else
    # Separate source and object directories preserve the exact single-slot build.
    dual="$build/output-slot-source"
    mkdir -p "$dual" "$build/tests/regression/unified_eval_two"
    cp "$here"/unified_eval/{kernel.cpp,common.h,main.cpp} "$dual/"
    (cd "$dual" && patch -s -p1 < "$here/output_slots/two.patch")
    sed "s|^SRC_DIR := .*|SRC_DIR := $dual|" "$app/Makefile" > "$build/tests/regression/unified_eval_two/Makefile"
    app="$build/tests/regression/unified_eval_two"
    make -s -C "$app"
  fi
  (cd "$app" && sha256sum kernel.vxbin) > "$out/slots${slots}.sha256"
  if [[ "$slots" == 1 ]]; then cmp "$out/slots1.sha256" "$here/results/observed/kernel.sha256"; fi
  for k in "${sizes[@]}"; do
    for seed in 1 2026; do
      name="$out/slots${slots}_k${k}_s${seed}"
      (cd "$app" && timeout 240 ./unified_eval intra "$k" "$seed" observed) > "$name.log" 2> "$name.events" || { tail "$name.log" "$name.events"; exit 1; }
      gzip -nf "$name.events"
      tail -1 "$name.log"
    done
  done
done

