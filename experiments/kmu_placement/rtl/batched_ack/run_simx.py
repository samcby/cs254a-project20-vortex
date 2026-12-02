"""Check both acknowledgement policies with the original four-tile SimX host."""
import argparse
import hashlib
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "batched_publish"))
from check_runs import run


def main(out):
    root = Path(os.environ.get("PROJECT20_WORK_ROOT", Path.home() / "cs254a/project20"))
    build = root / "kmu-placement-rtl/vortex/build32-rtl-placement-system"
    apps = build / "tests/regression"
    for line in (out / "images.sha256").read_text().splitlines():
        expected, name = line.split()
        assert hashlib.sha256((apps / name).read_bytes()).hexdigest() == expected, name
    for variant, app in (("single", "spatial_gemm_publish_pair"), ("pair", "spatial_gemm_ack_pair")):
        run(apps / app, build / "sw/runtime", "simx", out / f"simx_{variant}.log")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path, default=HERE / "results", nargs="?")
    main(parser.parse_args().out.resolve())
