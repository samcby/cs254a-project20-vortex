"""Run the functional controls or replay the paired kernel with the RTL LSU observer."""
import argparse
import csv
import gzip
import hashlib
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "queue_trace"))
import rtl_core_trace
import rtl_l2_trace


def run(app, runtime, backend, destination):
    env = dict(os.environ, VORTEX_DRIVER=backend, LD_LIBRARY_PATH=str(runtime))
    for key in ("KMU_TWO_TILES", "SIMX_FUNCTIONAL", "VORTEX_PROFILING"):
        env.pop(key, None)
    # The host loads kernel.vxbin from cwd. Keep auxiliary simulator output
    # separate from the parallel wall-clock replay of the same device image.
    with tempfile.TemporaryDirectory(prefix="p20-publish-") as scratch:
        shutil.copy2(app / "kernel.vxbin", Path(scratch) / "kernel.vxbin")
        command = ["timeout", "1500", "stdbuf", "-oL", "-eL", app / "spatial_gemm",
                   "split", "16", "1", "0,1"]
        opener = gzip.open if destination.suffix == ".gz" else open
        with subprocess.Popen(command, cwd=scratch, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT) as proc:
            with opener(destination, "wb") as log:
                for line in proc.stdout:
                    log.write(line)
                    if line.startswith((b"STAGES ", b"RESULT ", b"PASSED!", b"FAILED!")):
                        print(line.decode().strip(), flush=True)
            if proc.wait():
                raise RuntimeError(f"Failed {backend} run, see {destination}")
    with opener(destination, "rt") as log:
        assert any(line.strip() == "PASSED!" for line in log)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("step", choices=("simx", "prepare-lsu", "pair-lsu"))
    p.add_argument("out", type=Path, nargs="?", default=HERE / "results")
    args = p.parse_args()
    src = Path(os.environ.get("PROJECT20_WORK_ROOT", Path.home() / "cs254a/project20")) / "kmu-placement-rtl/vortex"
    build = src / "build32-rtl-placement-system"
    apps = build / "tests/regression"
    if args.step == "prepare-lsu":
        rtl_l2_trace.build(src, rtl_core_trace.instrument, "queue-core-observer")
        return
    out = args.out.resolve()
    out.mkdir(exist_ok=True, parents=True)
    for line in (out / "images.sha256").read_text().splitlines():
        expected, name = line.split()
        assert hashlib.sha256((apps / name).read_bytes()).hexdigest() == expected, name
    single, pair = apps / "spatial_gemm", apps / "spatial_gemm_publish_pair"
    if args.step == "pair-lsu":
        run(pair, src / "build32-rtl-placement-dpi/queue-core-observer", "rtlsim", out / "rtl_pair_core.log.gz")
        return
    with (out / "store_pcs.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["policy", "pc", "instruction"])
        for policy, app in (("single", single), ("pair", pair)):
            for line in (app / "kernel.dump").read_text().splitlines():
                ins = re.match(r"^\s*([0-9a-f]+):\s+[0-9a-f]+\s+(fsw\s+.+)$", line)
                if ins:
                    writer.writerow([policy, ins[1], ins[2].strip()])
            run(app, build / "sw/runtime", "simx", out / f"simx_{policy}.log")


if __name__ == "__main__":
    main()
