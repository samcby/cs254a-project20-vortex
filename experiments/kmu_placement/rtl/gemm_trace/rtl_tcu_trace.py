"""Passively trace accepted dot-product uops, all five valid stages and fence/scan overlap."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import os
from pathlib import Path
import re
import subprocess
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "queue_trace"))
import rtl_l2_trace


def instrument(processor, header):
    processor = rtl_l2_trace.instrument(processor, header)
    top = "rtlsim_shim__DOT__vortex__DOT__g_clusters__BRA__0__KET____DOT__cluster__DOT__"

    def field(name, width):
        assert re.search(rf"CData/\*{width-1}:0\*/\s+{re.escape(name)};", header), name
        return "device_->rootp->" + name

    sample = ["{", "const auto cycle = (unsigned long long)(timestamp / 2 - 1);"]
    fence = []
    for core in range(2):
        stem = (top + f"g_sockets__BRA__{core}__KET____DOT__socket__DOT__g_cores__BRA__0__KET__"
                "__DOT__core__DOT__execute__DOT__")
        fence.append(field(stem + "lsu_unit__DOT__g_blocks__BRA__0__KET____DOT__lsu_slice__DOT__fence_lock", 1))
        pipes = []
        for block in range(4):
            name = stem + f"tcu_unit__DOT__g_blocks__BRA__{block}__KET____DOT__tcu_core__DOT__fedp_delay_pipe"
            pipes.append(field(name, 5))
        packed = " | ".join(f"(unsigned({signal}) << {5*b})" for b, signal in enumerate(pipes))
        # Bit 4 of each block's five-bit delay register captures fedp_enqueue
        # on this edge. Bits 3..0 track the same uop on subsequent cycles.
        sample += [f"unsigned pipe{core} = {packed};",
                   f'if (pipe{core}) fprintf(stderr, "TCU %llu {core} %05x\\n", cycle, pipe{core});']
    scans = []
    for bank in range(4):
        name = top + (f"l2cache__DOT__g_cache__DOT__cache__DOT__g_banks__BRA__{bank}__KET____DOT__"
                      "bank__DOT__cache_flush__DOT__state")
        scans.append(f"({field(name, 3)} == 3)")
    for label, signals in (("fence", fence), ("scan", scans)):
        mask = " | ".join(f"(unsigned({s}) << {i})" for i,s in enumerate(signals))
        sample += [f"static int previous_{label} = -1;", f"int {label} = {mask};",
                   f"if ({label} != previous_{label}) {{",
                   f'  fprintf(stderr, "{label.upper()} %llu %x\\n", cycle, {label});',
                   f"  previous_{label} = {label};", "}"]
    sample.append("}")
    marker = "    this->mem_bus_eval(1);"
    assert processor.count(marker) == 1
    return processor.replace(marker, "\n".join(sample) + "\n" + marker)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path, nargs="?", default=HERE / "results")
    out = parser.parse_args().out.resolve()
    out.mkdir(exist_ok=True, parents=True)
    work = Path(os.environ.get("PROJECT20_WORK_ROOT", Path.home() / "cs254a/project20"))
    src = work / "kmu-placement-rtl/vortex"
    app = src / "build32-rtl-placement-system/tests/regression/spatial_gemm"
    expected = (HERE.parent / "system-results/kernel.sha256").read_text().split()[0]
    assert hashlib.sha256((app / "kernel.vxbin").read_bytes()).hexdigest() == expected
    overlay = rtl_l2_trace.build(src, instrument, "gemm-tcu-observer")
    env = dict(os.environ, VORTEX_DRIVER="rtlsim",
               LD_LIBRARY_PATH=str(overlay) + ":" + os.environ.get("LD_LIBRARY_PATH", ""))
    for key in ("SIMX_FUNCTIONAL", "VORTEX_PROFILING", "KMU_TWO_TILES"):
        env.pop(key, None)

    def run(mapping):
        assignment = "0,1" if mapping == "split" else "default"
        path = out / f"rtl_tcu_{mapping}.log"
        with path.open("w") as stream:
            subprocess.run(["stdbuf", "-oL", "-eL", "./spatial_gemm", mapping, "16", "1", assignment],
                           cwd=app, env=env, stdout=stream, stderr=subprocess.STDOUT, check=True, timeout=1200)
        assert path.read_text().splitlines()[-1] == "PASSED!", path
        print(f"{mapping}: PASS")

    with ThreadPoolExecutor(2) as pool:
        list(pool.map(run, ("fused", "split")))


if __name__ == "__main__":
    main()
