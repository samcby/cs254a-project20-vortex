"""Replay a 2x2 Vortex queue-policy experiment on one passive RTL model."""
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
from batched_publish.analyze import host_check
from batched_publish.run_rtl import digest

CASES = ("ss", "sp", "ps", "pp")


def run_case(case, apps, observer, out, hashes, shared, *, host=None, check=host_check):
    name = "spatial_gemm_factor_" + case
    image = apps / name / "kernel.vxbin"
    sha = digest(image)
    assert sha == hashes[name + "/kernel.vxbin"]
    if host is None:
        host = apps / "spatial_gemm/spatial_gemm"
        assert shared["host"] == hashes[name + "/spatial_gemm"] == digest(apps / name / "spatial_gemm")
    else:
        assert shared["host"] == hashes[host.relative_to(apps).as_posix()] == digest(host)
    env = dict(os.environ, VORTEX_DRIVER="rtlsim", LD_LIBRARY_PATH=str(observer))
    for key in ("SIMX_FUNCTIONAL", "VORTEX_PROFILING", "KMU_TWO_TILES"):
        env.pop(key, None)
    rtl_log = out / f"rtl_{case}.log"
    core_log = out / f"core_{case}.log.gz"
    rtl_part = rtl_log.with_name(rtl_log.name + ".part")
    core_part = core_log.with_name(core_log.name + ".part")
    with tempfile.TemporaryDirectory(prefix=f"vortex-factor-{case}-") as scratch:
        (Path(scratch) / "kernel.vxbin").symlink_to(image)
        command = ["timeout", "1500", "stdbuf", "-oL", "-eL", host, "split", "16", "1", "0,1"]
        with rtl_part.open("wb") as log, gzip.open(core_part, "wb") as full:
            for label, value in dict(kernel=sha, **shared).items():
                line = f"INPUT {label}_sha256={value}\n".encode()
                log.write(line)
                full.write(line)
            log.flush()
            saw_core = False
            with subprocess.Popen(command, cwd=scratch, env=env, stdout=subprocess.PIPE,
                                  stderr=subprocess.STDOUT) as proc:
                for line in proc.stdout:
                    full.write(line)
                    if line.startswith(b"CORE "):
                        saw_core = True
                    else:
                        log.write(line)
                        log.flush()
                rc = proc.wait()
                if rc:
                    raise subprocess.CalledProcessError(rc, command)
    lines = rtl_part.read_text().splitlines()
    assert saw_core, case
    check(lines)
    for tag in ("RUN_BEGIN ", "RUN_END ", "STAGES ", "RESULT "):
        assert sum(line.startswith(tag) for line in lines) == 1, (case, tag)
    assert any(line.startswith("L2_AMO ") for line in lines)
    assert any(line.startswith("SCAN ") for line in lines)
    assert any(line.startswith("FENCE ") for line in lines)
    core_part.replace(core_log)
    rtl_part.replace(rtl_log)
    print(case, *[s for s in lines if s.startswith(("RUN_", "STAGES ", "RESULT ", "PASSED!"))], sep="\n", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path, nargs="?", default=HERE / "results")
    p.add_argument("--cases", choices=CASES, nargs="+", default=CASES)
    p.add_argument("--jobs", type=int, choices=range(1, 5), default=4)
    args = p.parse_args()
    if len(set(args.cases)) != len(args.cases):
        p.error("each selected case must be unique")
    src = Path(os.environ.get("PROJECT20_WORK_ROOT", Path.home() / "cs254a/project20")) / "kmu-placement-rtl/vortex"
    apps = src / "build32-rtl-placement-system/tests/regression"
    rtl = src / "build32-rtl-placement-dpi"
    observer = rtl / "factorial-observer"
    shared = dict(host=digest(apps / "spatial_gemm/spatial_gemm"), observer=digest(observer / "librtlsim.so"),
                  config=digest(rtl / "sw/runtime/rtlsim_config.stamp"))
    out = args.out.resolve()
    hashes = {name: sha for sha, name in (s.split() for s in (out / "images.sha256").read_text().splitlines())}
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        futures = [pool.submit(run_case, case, apps, observer, out, hashes, shared) for case in args.cases]
        for f in futures:
            f.result()


if __name__ == "__main__":
    main()
