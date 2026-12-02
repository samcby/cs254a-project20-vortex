"""Run independent heavy GEMM + postprocessing launches on the two-core RTL model."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import os
from pathlib import Path
import subprocess
import tempfile
import time


HERE = Path(__file__).resolve().parent
LENGTHS = [8, 16, 32, 64, 96, 128]
CASES = {"fused": ("fused", "4", "default"),
         "w4": ("split", "4", "0,1"), "w8": ("split", "8", "0,1")}


def digest(path):
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            sha.update(chunk)
    return sha.hexdigest()


def replay(tiles, case, app, observer, hashes, out, timeout):
    log = out / f"rtl_{case}_t{tiles}.log"
    header = "".join(f"INPUT {key}_sha256={sha}\n" for key, sha in hashes.items())
    if log.is_file():
        previous = log.read_text()
        if previous.startswith(header) and previous.rstrip().endswith("PASSED!"):
            return f"Verified inputs for existing {log.name}"
        raise ValueError(f"Existing {log} differs; select a fresh output directory")
    pending = log.with_suffix(".log.part")
    env = dict(os.environ, VORTEX_DRIVER="rtlsim", LD_LIBRARY_PATH=str(observer),
               P20_OUTPUT_TILES=str(tiles))
    for key in ("SIMX_FUNCTIONAL", "VORTEX_PROFILING", "KMU_TWO_TILES", "VORTEX_CP_POLL_TIMEOUT_S"):
        env.pop(key, None)
    mode, warps, mapping = CASES[case]
    command = ["stdbuf", "-oL", "-eL", app/"spatial_gemm", mode, "256", "1", warps, mapping]
    start = time.monotonic()
    print(f"Starting {case}, {tiles} tiles", flush=True)
    with tempfile.TemporaryDirectory(prefix=f"p20-long-{case}-{tiles}-") as work:
        (Path(work)/"kernel.vxbin").symlink_to(app/"kernel.vxbin")
        with pending.open("w") as stream:
            stream.write(header)
            stream.flush()
            subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, env=env,
                           cwd=work, timeout=timeout, check=True)
    lines = pending.read_text().splitlines()
    begin, = [int(s.split()[1]) for s in lines if s.startswith("RUN_BEGIN ")]
    end, = [int(s.split()[1]) for s in lines if s.startswith("RUN_END ") and s.endswith("busy=0")]
    result, = [s for s in lines if s.startswith("RESULT ")]
    if (not lines[-1] == "PASSED!" or not all(f" {k}=0 " in result + " " for k in
            ("errors", "slot_errors", "flag_errors")) or end <= begin or
            sum(s.startswith("LONG_TILE ") for s in lines) != tiles):
        raise RuntimeError(f"Validation failed in {pending}")
    pending.replace(log)
    return f"{case}, {tiles} tiles: {end-begin:,} RTL cycles ({time.monotonic()-start:.1f}s)"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", nargs="?", type=Path, default=HERE/"results")
    parser.add_argument("--tiles", nargs="+", type=int, default=LENGTHS)
    parser.add_argument("--cases", nargs="+", choices=CASES, default=list(CASES))
    parser.add_argument("--jobs", type=int, default=3)
    parser.add_argument("--observer", choices=["long-observer", "long-observer-O1", "long-observer-O1-dpiO3"],
                        default="long-observer")
    parser.add_argument("--timeout", type=int, default=86400, help="wall seconds per launch")
    args = parser.parse_args()
    if (args.jobs < 1 or args.timeout < 1 or len(set(args.cases)) != len(args.cases)
            or len(set(args.tiles)) != len(args.tiles)
            or any(n < 8 or n > 128 or n % 4 for n in args.tiles)):
        parser.error("select unique cases and valid tile counts (8..128, step four)")
    root = Path(os.environ.get("PROJECT20_WORK_ROOT", Path.home()/"cs254a/project20"))
    src = root/"kmu-placement-rtl/vortex"
    app = src/"build32-rtl-placement-system/tests/regression/spatial_gemm_long_heavy56"
    rtl = src/"build32-rtl-placement-dpi"
    observer = rtl/args.observer
    hashes = {key: digest(path) for key, path in
              (("kernel", app/"kernel.vxbin"), ("host", app/"spatial_gemm"),
               ("observer", observer/"librtlsim.so"), ("config", rtl/"sw/runtime/rtlsim_config.stamp"))}
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        jobs = [pool.submit(replay, n, c, app, observer, hashes, out, args.timeout)
                for n in args.tiles for c in args.cases]
        for job in as_completed(jobs):
            print(job.result(), flush=True)


if __name__ == "__main__":
    main()
