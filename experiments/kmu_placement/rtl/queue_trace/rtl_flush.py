"""Observe per-core fence locks and L2 scan intervals in the unchanged four-round run."""
import argparse
import os
from pathlib import Path
import re
import subprocess
from rtl_l2_trace import build

here = Path(__file__).resolve().parent
work = Path(os.environ.get("PROJECT20_WORK_ROOT", Path.home() / "cs254a/project20"))
src = work / "kmu-placement-rtl/vortex"
app = work / "kmu-placement-rtl/queue-four-rounds/warp_tile_queue"
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("out", type=Path, nargs="?", default=here / "results")
results = parser.parse_args().out.resolve()
results.mkdir(exist_ok=True, parents=True)
header = (src / "build32-rtl-placement-dpi/sw/runtime/librtlsim.so.obj_dir/Vrtlsim_shim___024root.h").read_text()
top = "rtlsim_shim__DOT__vortex__DOT__g_clusters__BRA__0__KET____DOT__cluster__DOT__"


def signal(pattern):
    names = re.findall(r"\s(" + top + pattern + r");", header)
    if len(names) != 1:
        raise ValueError((pattern, names))
    return "device_->rootp->" + names[0]


lines = ["const auto n = (unsigned long long)(timestamp / 2 - 1);"]
for bank in range(4):
    prefix = (r"l2cache__DOT__g_cache__DOT__cache__DOT__g_banks__BRA__" + str(bank)
              + "__KET____DOT__bank__DOT__")
    state = signal(prefix + "cache_flush__DOT__state")
    # The post-edge AMO registers give common hardware landmarks for alignment
    # with the separate L2 event observer, including any offset in host startup.
    amo = prefix + "g_amo__DOT__amo__DOT__g_commit__DOT__cmp_"
    valid, op, rhs = [signal(amo + field) for field in ("valid", "op", "rhs")]
    lines += [f"static int prev_state_{bank} = -1;",
              f"if ({state} != prev_state_{bank}) {{",
              f'  fprintf(stderr, "SCAN %llu {bank} %u\\n", n, unsigned({state}));',
              f"  prev_state_{bank} = {state};", "}",
              f"if ({valid})",
              f'  fprintf(stderr, "ATOMIC %llu {bank} %u %llu\\n", n, unsigned({op}), (unsigned long long){rhs});']
for core in range(2):
    lock = signal(f"g_sockets__BRA__{core}__KET__\\w+lsu_slice__DOT__fence_lock")
    lines += [f"static int prev_fence_{core} = -1;",
              f"if ({lock} != prev_fence_{core}) {{",
              f'  fprintf(stderr, "FENCE %llu {core} %u\\n", n, unsigned({lock}));',
              f"  prev_fence_{core} = {lock};", "}"]

def instrument(processor, _header):
    sample = "    this->mem_bus_eval(1);"
    assert processor.count(sample) == 1
    return processor.replace(sample, "\n".join(lines) + "\n" + sample)


overlay = build(src, instrument, "queue-flush-observer")

subprocess.run(["sha256sum", "-c", str(here.parent / "results/queue_control/short_images.sha256")],
               cwd=app, check=True)
env = dict(os.environ, VORTEX_DRIVER="rtlsim", LD_LIBRARY_PATH=str(overlay) + ":" + os.environ.get("LD_LIBRARY_PATH", ""))
for key in ("SIMX_FUNCTIONAL", "VORTEX_PROFILING"):
    env.pop(key, None)
with (results / "rtl_flush.log").open("w") as out:
    subprocess.run(["./warp_tile_queue", "2", "0", "1", "32"], cwd=app, env=env, stdout=out,
                   stderr=subprocess.STDOUT, timeout=360, check=True)
