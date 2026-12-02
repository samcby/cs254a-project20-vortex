"""Run paired eight-tile RTL with four or eight active consumer warps in a 256-thread CTA."""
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
from eight_heavy56.run_rtl import check_functional, digest, hashes_from, record


def run(warps, app, observer, hashes, out, timeout, elements=None):
    label = f"w{warps}" if elements is None else f"w{warps}e{elements}"
    batch_arg = [] if elements is None else [str(elements)]
    simx = (out/f"simx_{label}.log").read_text().splitlines()
    assert simx[-1] == "PASSED!" and record(simx, "HEAVY")["post_warps"] == str(warps)
    assert record(simx, "LAUNCH")["block_threads"] == "256"
    rtl = out/f"rtl_{label}.log"
    trace = out/f"core_{label}.log.gz"
    pending = rtl.with_suffix(".log.part")
    full_pending = trace.with_suffix(".gz.part")
    env = dict(os.environ, VORTEX_DRIVER="rtlsim", LD_LIBRARY_PATH=str(observer))
    for k in ("SIMX_FUNCTIONAL", "VORTEX_PROFILING", "KMU_TWO_TILES"):
        env.pop(k, None)
    header = "".join(f"INPUT {key}_sha256={sha}\n" for key, sha in hashes.items()).encode()
    with tempfile.TemporaryDirectory(prefix=f"heavy56-{label}-") as scratch:
        (Path(scratch)/"kernel.vxbin").symlink_to(app/"kernel.vxbin")
        cmd = ["timeout", str(timeout), "stdbuf", "-oL", "-eL", app/"spatial_gemm",
               "split", "256", "1", str(warps), *batch_arg, "0,1"]
        with pending.open("wb") as short, gzip.open(full_pending, "wb", compresslevel=3) as full:
            full.write(header)
            short.write(header)
            short.flush()
            core_events = 0
            with subprocess.Popen(cmd, cwd=scratch, env=env, stdout=subprocess.PIPE,
                                  stderr=subprocess.STDOUT) as proc:
                for line in proc.stdout:
                    full.write(line)
                    if line.startswith(b"CORE "):
                        core_events += 1
                    else:
                        short.write(line)
                        short.flush()
                if proc.wait():
                    raise subprocess.CalledProcessError(proc.returncode, cmd)
    lines = pending.read_text().splitlines()
    check_functional(lines, simx)
    for tag in ("ADDR", "LAUNCH"):
        assert record(lines, tag) == record(simx, tag)
    if elements is not None:
        assert record(lines, "BATCH") == record(simx, "BATCH") == {"elements_per_lane": str(elements)}
    assert core_events > 0
    begin, = [int(s.split()[1]) for s in lines if s.startswith("RUN_BEGIN ")]
    end, = [int(s.split()[1]) for s in lines if s.startswith("RUN_END ") and s.endswith("busy=0")]
    assert end > begin
    full_pending.replace(trace)
    pending.replace(rtl)
    print(f"{label}: verified {end-begin:,} launch-to-idle cycles and {core_events:,} core events.", flush=True)


def main(args, *, app_name="spatial_gemm_eight_heavy56_w4", cases=None):
    out = args.out.resolve()
    work = Path(os.environ.get("PROJECT20_WORK_ROOT", Path.home()/"cs254a/project20"))
    src = work/"kmu-placement-rtl/vortex"
    apps = src/"build32-rtl-placement-system/tests/regression"
    app = apps/app_name
    rtl = src/"build32-rtl-placement-dpi"
    observer = rtl/"factorial-observer"
    manifest = hashes_from(out/"images.sha256")
    hashes = {"kernel":digest(app/"kernel.vxbin"), "host":digest(app/"spatial_gemm"),
              "observer":digest(observer/"librtlsim.so"), "config":digest(rtl/"sw/runtime/rtlsim_config.stamp")}
    for key, filename in (("kernel","kernel.vxbin"),("host","spatial_gemm")):
        assert hashes[key] == manifest[f"{app.name}/{filename}"]
    old = (HERE.parent/"eight_heavy56/results/rtl_pp.log").read_text().splitlines()
    for key in ("observer","config"):
        assert old.count(f"INPUT {key}_sha256={hashes[key]}") == 1
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        if cases is None:
            cases = [(width, None) for width in args.warps]
        tasks = [pool.submit(run, n, app, observer, hashes, out, args.timeout, elements) for n, elements in cases]
        for task in tasks:
            task.result()


def parse_args(folder, widths, description):
    p = argparse.ArgumentParser(description=description)
    p.add_argument("out", type=Path, nargs="?", default=folder/"results")
    p.add_argument("--warps", nargs="+", type=int, choices=widths, default=widths)
    p.add_argument("--jobs", type=int, choices=(1,2), default=2)
    p.add_argument("--timeout", type=int, default=7200, help="wall seconds per fresh RTL process")
    args = p.parse_args()
    if len(set(args.warps)) != len(args.warps) or args.timeout < 1:
        p.error("select each warp count once and a positive timeout")
    return args


if __name__ == "__main__":
    main(parse_args(HERE, (4, 8), __doc__))
