"""Relink a passive RTL observer and replay both four-tile GEMM mappings."""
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
    # Edge n is the rising edge captured just before mem_bus_eval(1).
    # At run() entry and exit timestamp/2 is the index of the NEXT edge.
    marker = "    // pulse start for one cycle"
    assert processor.count(marker) == 1
    processor = processor.replace(marker, '    fprintf(stderr, "RUN_BEGIN %llu\\n", '
                                  '(unsigned long long)(timestamp / 2));\n' + marker)
    marker = "    if (cout_drainer) cout_drainer->tick(); // final flush"
    assert processor.count(marker) == 1
    processor = processor.replace(marker, '    fprintf(stderr, "RUN_END %llu busy=%u\\n", '
                                  '(unsigned long long)(timestamp / 2), unsigned(device_->busy));\n' + marker)
    cluster = "rtlsim_shim__DOT__vortex__DOT__g_clusters__BRA__0__KET____DOT__cluster__DOT__"
    fields = []
    for bank in range(4):
        fields.append(("SCAN", bank, "l2cache__DOT__g_cache__DOT__cache__DOT__"
                       f"g_banks__BRA__{bank}__KET____DOT__bank__DOT__cache_flush__DOT__state"))
    for core in range(2):
        base = f"g_sockets__BRA__{core}__KET____DOT__socket__DOT__g_cores__BRA__0__KET____DOT__core__DOT__"
        fields.append(("FENCE", core, base + "execute__DOT__lsu_unit__DOT__g_blocks__BRA__0__KET__"
                       "__DOT__lsu_slice__DOT__fence_lock"))
        fields.append(("ACTIVE", core, base + "scheduler__DOT__cycles"))
    snippet = ["{", "const auto n = (unsigned long long)(timestamp / 2 - 1);"]
    for tag, idx, name in fields:
        signal = cluster + name
        assert re.search(r"\s" + re.escape(signal) + ";", header), signal
        snippet += ["{", f"const auto raw = device_->rootp->{signal};"]
        if tag == "ACTIVE":
            snippet += ["static unsigned long long last_cycles = 0;",
                        "const int current = (raw == last_cycles + 1);", "last_cycles = raw;"]
        else:
            snippet += ["const int current = int(raw);"]
        snippet += ["static int prev = -1;", "if (prev != current) {",
                    f'  fprintf(stderr, "{tag} %llu {idx} %d\\n", n, current);',
                    "  prev = current;", "}", "}"]
    snippet += ["}"]
    marker = "    this->mem_bus_eval(1);"
    assert processor.count(marker) == 1
    return processor.replace(marker, "\n".join(snippet) + "\n" + marker)


def main(out):
    work = Path(os.environ.get("PROJECT20_WORK_ROOT", Path.home() / "cs254a/project20"))
    src = work / "kmu-placement-rtl/vortex"
    app = src / "build32-rtl-placement-system/tests/regression/spatial_gemm"
    expected = (HERE.parent / "system-results/kernel.sha256").read_text().split()[0]
    assert hashlib.sha256((app / "kernel.vxbin").read_bytes()).hexdigest() == expected
    overlay = rtl_l2_trace.build(src, instrument, "gemm-fence-observer")
    out.mkdir(exist_ok=True, parents=True)
    env = dict(os.environ, VORTEX_DRIVER="rtlsim", LD_LIBRARY_PATH=str(overlay) + ":" + os.environ.get("LD_LIBRARY_PATH", ""))
    for key in ("SIMX_FUNCTIONAL", "VORTEX_PROFILING", "KMU_TWO_TILES"):
        env.pop(key, None)

    def run(mode):
        args = ["./spatial_gemm", mode, "16", "1", "0,1" if mode == "split" else "default"]
        log = out / f"rtl_fence_{mode}.log"
        with log.open("w") as stream:
            proc = subprocess.run(["timeout", "1500", "stdbuf", "-oL", "-eL", *args], cwd=app, env=env,
                                  stdout=stream, stderr=subprocess.STDOUT)
        proc.check_returncode()
        lines = log.read_text().splitlines()
        assert lines[-1] == "PASSED!" and sum(line.startswith("RUN_BEGIN ") for line in lines) == 1
        print(mode, *[line for line in lines if line.startswith(("RUN_", "RESULT ", "STAGES "))], sep="\n", flush=True)

    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(run, ["fused", "split"]))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path, nargs="?", default=HERE / "results")
    main(p.parse_args().out.resolve())
