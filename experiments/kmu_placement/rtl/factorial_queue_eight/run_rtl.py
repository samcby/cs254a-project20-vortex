"""Replay the four archived queue-policy images on eight output tiles."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from batched_publish.analyze import host_check
from factorial_queue.run_rtl import CASES, digest, run_case


def hashes_from(path):
    return {name: sha for sha, name in (line.split() for line in path.read_text().splitlines())}


def check_eight(lines):
    result = host_check(lines, tile_count=8, output_hash="15631502380917375781")
    assert tuple(int(result[k]) for k in ("positive", "negative", "zero")) == (7973, 8137, 274)
    assert lines.count("PREFIX elements=8192 output_hash=8943531074603557669") == 1
    assert lines.count("FLAGS ready=7,8 ack=7,8") == 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path, default=HERE / "results", nargs="?")
    parser.add_argument("--cases", choices=CASES, nargs="+", default=CASES)
    parser.add_argument("--jobs", type=int, choices=range(1, 5), default=4)
    args = parser.parse_args()
    if len(set(args.cases)) != len(args.cases):
        parser.error("select each case only once")
    out = args.out.resolve()
    hashes = hashes_from(out / "images.sha256")
    original = hashes_from(HERE.parent / "factorial_queue/results/images.sha256")
    for case in CASES:
        name = f"spatial_gemm_factor_{case}/kernel.vxbin"
        assert hashes[name] == original[name], f"previous device image changed: {case}"
    for case in CASES:
        check_eight((out / f"simx_{case}.log").read_text().splitlines())
    src = Path(os.environ.get("PROJECT20_WORK_ROOT", Path.home() / "cs254a/project20")) / "kmu-placement-rtl/vortex"
    apps = src / "build32-rtl-placement-system/tests/regression"
    rtl = src / "build32-rtl-placement-dpi"
    host = apps / "spatial_gemm_factor_eight/spatial_gemm"
    observer = rtl / "factorial-observer"
    shared = dict(host=digest(host), observer=digest(observer / "librtlsim.so"),
                  config=digest(rtl / "sw/runtime/rtlsim_config.stamp"))
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        jobs = [pool.submit(run_case, case, apps, observer, out, hashes, shared, host=host, check=check_eight)
                for case in args.cases]
        for job in jobs:
            job.result()


if __name__ == "__main__":
    main()
