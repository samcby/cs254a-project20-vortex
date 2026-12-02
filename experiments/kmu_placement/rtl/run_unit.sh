#!/usr/bin/env bash
# Compile the actual KMU and one real two-output launch router with RV32 DCRs.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
work=${PROJECT20_WORK_ROOT:-$HOME/cs254a/project20}
src=${2:-$work/kmu-placement-rtl/vortex}
out=${1:-$here/results/unit}
verilator="${PROJECT20_TOOLCHAIN_DIR:-$work/tools-v3.0.1}/verilator/bin/verilator"
obj=${PROJECT20_KMU_UNIT_BUILD:-$work/kmu-placement-rtl/build-kmu-unit}
mkdir -p "$out" "$obj/include"
out=$(realpath "$out")
rtl="$src/hw/rtl"
flags="-DVX_CFG_XLEN=32 -DVX_CFG_NUM_CLUSTERS=1 -DVX_CFG_NUM_CORES=2 -DVX_CFG_SOCKET_SIZE=1 -DVX_CFG_NUM_WARPS=8 -DVX_CFG_NUM_THREADS=32"
python3 "$src/ci/gen_config.py" --config "$src/VX_config.toml" --cflags "$flags" --format verilog --resolved --output "$obj/include/VX_config.vh"
XLEN=32 python3 "$src/ci/gen_config.py" --config "$src/VX_types.toml" --format verilog --resolved --output "$obj/include/VX_types.vh"
# Verilator's generated makefiles do not quote Windows-mount paths containing spaces.
cp "$here/placement_tb.sv" "$obj/placement_tb.sv"
cd "$obj"
{
  "$verilator" --version
  git -C "$src" rev-parse HEAD
  sha256sum "$rtl/VX_kmu.sv" "$rtl/core/VX_kmu_bus_arb.sv" "$rtl/interfaces/VX_kmu_bus_if.sv" placement_tb.sv
  echo "$flags"
  "$verilator" --binary -j 4 --timing --assert --language 1800-2012 --top-module placement_tb \
    -DVX_CFG_XLEN=32 -DVX_CFG_XLEN_32 \
    -I"$obj/include" -I"$rtl" -I"$rtl/libs" -I"$rtl/interfaces" -I"$rtl/core" \
    -Wno-DECLFILENAME -DSIMULATION "$rtl/VX_gpu_pkg.sv" "$rtl/VX_trace_pkg.sv" \
    "$rtl/interfaces/VX_kmu_bus_if.sv" "$rtl/VX_kmu.sv" "$rtl/core/VX_kmu_bus_arb.sv" placement_tb.sv
} >"$out/build.log" 2>&1 || { tail -40 "$out/build.log"; exit 1; }
ulimit -c 0
./obj_dir/Vplacement_tb 2>&1 | tee "$out/test.log"
grep -Fxq 'PASSED!' "$out/test.log"

