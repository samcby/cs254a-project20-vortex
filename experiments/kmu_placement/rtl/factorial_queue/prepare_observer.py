"""Relink the existing RTL model to log queue transactions, cache activity and core accesses in one run."""
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "gemm_trace"))
from rtl_fence_trace import instrument as fence_instrument
from rtl_l2_trace import build
from rtl_core_trace import add_core_events


def instrument(processor, header):
    return add_core_events(fence_instrument(processor, header), header)


if __name__ == "__main__":
    src = Path(os.environ.get("PROJECT20_WORK_ROOT", Path.home() / "cs254a/project20")) / "kmu-placement-rtl/vortex"
    print(build(src, instrument, "factorial-observer"))
