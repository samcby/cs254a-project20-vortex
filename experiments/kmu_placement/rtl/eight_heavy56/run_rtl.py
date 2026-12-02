"""Run the eight-tile K=256, 56-FMA fused and paired-queue cases on the two-core RTL model."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import gzip
import os
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from batched_publish.run_rtl import digest
from factorial_queue_eight.run_rtl import hashes_from

CASES = {"fused": ("fused", "default"), "pp": ("split", "0,1")}


def record(lines, tag):
    match, = [s for s in lines if s.startswith(tag+" ")]
    return dict(token.split("=", 1) for token in match.split()[1:])


def check_functional(rtl, simx):
    for lines in (simx, rtl):
        assert lines[-1] == "PASSED!"
    for name in ("PREFIX", "FLAGS", "PLACEMENT", "HEAVY"):
        assert record(simx, name) == record(rtl, name), name
    for name, timing in (("STAGES", ("wait0", "wait1")), ("RESULT", ("cycles", "cycles1"))):
        reference = record(simx, name)
        measured = record(rtl, name)
        assert reference.keys() == measured.keys()
        assert all(measured[k] == reference[k] for k in reference if k not in timing), name


def replay(case, host, image, observer, hashes, out, timeout):
    mode, placement = CASES[case]
    smoke = (out / f"simx_{case}.log").read_text().splitlines()
    assert smoke[-1] == "PASSED!", case
    env = dict(os.environ, VORTEX_DRIVER="rtlsim", LD_LIBRARY_PATH=str(observer))
    for key in ("SIMX_FUNCTIONAL", "VORTEX_PROFILING", "KMU_TWO_TILES"):
        env.pop(key, None)
    compact = out / f"rtl_{case}.log"
    full = out / f"core_{case}.log.gz"
    pending = compact.with_suffix(".log.part")
    pending_full = full.with_suffix(".gz.part")
    with tempfile.TemporaryDirectory(prefix=f"p20-heavy56-{case}-") as directory:
        (Path(directory) / "kernel.vxbin").symlink_to(image)
        command = ["timeout", str(timeout), "stdbuf", "-oL", "-eL", host, mode, "256", "1", placement]
        with pending.open("wb") as log, gzip.open(pending_full, "wb", compresslevel=3) as trace:
            for field, sha in hashes.items():
                line = f"INPUT {field}_sha256={sha}\n".encode()
                log.write(line)
                trace.write(line)
            log.flush()
            cores = set()
            with subprocess.Popen(command, cwd=directory, env=env, stdout=subprocess.PIPE,
                                  stderr=subprocess.STDOUT) as process:
                for line in process.stdout:
                    trace.write(line)
                    if line.startswith(b"CORE "):
                        if len(cores) < 2:
                            cores.add(next(word for word in line.split() if word.startswith(b"core=")))
                    else:
                        log.write(line)
                        log.flush()
                if process.wait():
                    raise RuntimeError(f"{case} exited with status {process.returncode}. See {pending}")
    rows = pending.read_text().splitlines()
    check_functional(rows, smoke)
    assert cores == {b"core=0", b"core=1"}
    begin, = [int(s.split()[1]) for s in rows if s.startswith("RUN_BEGIN ")]
    end, = [int(s.split()[1]) for s in rows if s.startswith("RUN_END ") and s.endswith("busy=0")]
    assert end > begin
    pending_full.replace(full)
    pending.replace(compact)
    print(f"{case}: verified {end-begin:,} device cycles", flush=True)


def main(args):
    out = args.out.resolve()
    work = Path(os.environ.get("PROJECT20_WORK_ROOT", Path.home() / "cs254a/project20"))
    src = work / "kmu-placement-rtl/vortex"
    rtl = src / "build32-rtl-placement-dpi"
    apps = src / "build32-rtl-placement-system/tests/regression"
    app = apps / "spatial_gemm_eight_heavy56"
    host, image = app / "spatial_gemm", app / "kernel.vxbin"
    observer = rtl / "factorial-observer"
    input_hashes = hashes_from(out / "images.sha256")
    hashes = {"kernel": digest(image), "host": digest(host),
              "observer": digest(observer / "librtlsim.so"),
              "config": digest(rtl / "sw/runtime/rtlsim_config.stamp")}
    for key, path in (("host", host), ("kernel", image)):
        assert input_hashes[path.relative_to(apps).as_posix()] == hashes[key], key
    light_log = HERE.parent / "factorial_eight_fused/results/rtl_fused.log"
    prior = dict(s.split()[1].split("=") for s in light_log.read_text().splitlines() if s.startswith("INPUT "))
    for key in ("observer", "config"):
        assert hashes[key] == prior[f"{key}_sha256"], key
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        jobs = [pool.submit(replay, case, host, image, observer, hashes, out, args.timeout)
                for case in args.cases]
        for job in jobs:
            job.result()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path, nargs="?", default=HERE / "results")
    p.add_argument("--cases", nargs="+", choices=CASES, default=list(CASES))
    p.add_argument("--jobs", type=int, choices=(1, 2), default=2)
    p.add_argument("--timeout", type=int, default=7200, help="wall-clock seconds per RTL launch")
    args = p.parse_args()
    if args.timeout < 1 or len(args.cases) != len(set(args.cases)):
        p.error("select unique cases and a positive timeout")
    main(args)
