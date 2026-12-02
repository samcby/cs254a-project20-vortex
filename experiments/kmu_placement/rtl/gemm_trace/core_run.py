"""Replay one four-tile placement workload using the existing LSU, commit and L2 probes."""
import argparse
import gzip
import hashlib
import os
from pathlib import Path
import subprocess
import sys

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent / "queue_trace"))
import rtl_core_trace
import rtl_l2_trace


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "fused", "split"))
    parser.add_argument("out", type=Path, nargs="?", default=here / "results")
    args = parser.parse_args()
    work = Path(os.environ.get("PROJECT20_WORK_ROOT", Path.home() / "cs254a/project20"))
    src = work / "kmu-placement-rtl/vortex"
    if args.mode == "prepare":
        rtl_l2_trace.build(src, rtl_core_trace.instrument, "queue-core-observer")
        return
    app = src / "build32-rtl-placement-system/tests/regression/spatial_gemm"
    overlay = src / "build32-rtl-placement-dpi/queue-core-observer"
    expected_hash = (here.parent / "system-results/kernel.sha256").read_text().split()[0]
    assert hashlib.sha256((app / "kernel.vxbin").read_bytes()).hexdigest() == expected_hash
    assert (overlay / "librtlsim.so").is_file()
    env = dict(os.environ, VORTEX_DRIVER="rtlsim", LD_LIBRARY_PATH=str(overlay) + ":" + os.environ.get("LD_LIBRARY_PATH", ""))
    for key in ("KMU_TWO_TILES", "SIMX_FUNCTIONAL", "VORTEX_PROFILING"):
        env.pop(key, None)
    mapping = "0,1" if args.mode == "split" else "default"
    out = args.out.resolve()
    out.mkdir(exist_ok=True, parents=True)
    cmd = ["timeout", "1200", "stdbuf", "-oL", "-eL", "./spatial_gemm", args.mode, "16", "1", mapping]
    summary = []
    with gzip.open(out / f"rtl_core_{args.mode}.log.gz", "wb") as archive:
        with subprocess.Popen(cmd, cwd=app, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT) as proc:
            for line in proc.stdout:
                archive.write(line)
                if not line.startswith((b"CORE ", b"L2_AMO ")):
                    summary.append(line.decode(errors="replace"))
            code = proc.wait()
    (out / f"rtl_core_{args.mode}_host.log").write_text("".join(summary))
    print("".join(summary), flush=True)
    if code or "PASSED!\n" not in summary:
        raise RuntimeError(f"{args.mode}: exit={code}, see host log")


if __name__ == "__main__":
    main()
