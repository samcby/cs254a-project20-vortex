"""Run the existing ILP images with passive probes, checking every legacy event on the fly."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import gzip
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from eight_heavy56.run_rtl import digest, hashes_from, record
from eight_heavy56_ilp.simx import APP, CASES

DEVICE = (b"CORE ", b"SCAN ", b"ACTIVE ", b"FENCE ", b"L2_AMO ", b"RUN_BEGIN ", b"RUN_END ")


def legacy_lines(stream):
    for line in stream:
        if not line.startswith((b"INPUT ", b"[VXDRV]")):
            yield line


def run(case, app, observer, inputs, old, out, timeout):
    warps, elements = case
    label = f"w{warps}e{elements}"
    original = old / f"core_{label}.log.gz"
    reference = (old / f"rtl_{label}.log").read_text().splitlines()
    for key in ("kernel", "host", "config", "observer"):
        expected = inputs["baseline_observer" if key == "observer" else key]
        assert reference.count(f"INPUT {key}_sha256={expected}") == 1
    result = out / f"fma_{label}.log.gz"
    pending = result.with_suffix(".gz.part")
    env = dict(os.environ, VORTEX_DRIVER="rtlsim", LD_LIBRARY_PATH=str(observer))
    for name in ("SIMX_FUNCTIONAL", "VORTEX_PROFILING", "KMU_TWO_TILES"):
        env.pop(name, None)
    readback = []
    observed_hash = hashlib.sha256()
    device_count = core_count = probe_count = 0
    with tempfile.TemporaryDirectory(prefix=f"project20-fma-{label}-") as scratch:
        (Path(scratch)/"kernel.vxbin").symlink_to(app/"kernel.vxbin")
        command = ["timeout", str(timeout), "stdbuf", "-oL", "-eL", app/"spatial_gemm",
                   "split", "256", "1", str(warps), str(elements), "0,1"]
        with gzip.open(original, "rb") as prior, pending.open("wb") as dest:
            baseline = legacy_lines(prior)
            with gzip.GzipFile(filename="", mode="wb", fileobj=dest, compresslevel=3, mtime=0) as probe:
                with subprocess.Popen(command, cwd=scratch, env=env, stdout=subprocess.PIPE,
                                      stderr=subprocess.STDOUT) as proc:
                    try:
                        for line in proc.stdout:
                            if line.startswith(b"FMA "):
                                probe.write(line)
                                probe_count += 1
                                continue
                            if line.startswith(b"[VXDRV]"):
                                continue
                            expected = next(baseline, None)
                            if expected != line:
                                raise ValueError(f"{label} legacy stream mismatch near event {device_count}: "
                                                 f"{line[:350]!r} vs {expected!r}")
                            if line.startswith(DEVICE):
                                observed_hash.update(line)
                                device_count += 1
                                core_count += int(line.startswith(b"CORE "))
                            if line.startswith((b"RUN_BEGIN ", b"RUN_END ")) or not line.startswith(DEVICE):
                                readback.append(line.decode().rstrip())
                        if proc.wait() != 0:
                            raise RuntimeError(f"{label} simulator failed, last readback {readback[-6:]}")
                    except BaseException:
                        if proc.poll() is None:
                            proc.terminate()
                        raise
            assert next(baseline, None) is None, f"{label} ended before the reference"

    assert readback[-1] == "PASSED!" and core_count and probe_count
    begin, = [int(s.split()[1]) for s in readback if s.startswith("RUN_BEGIN ")]
    end, = [int(s.split()[1]) for s in readback if s.startswith("RUN_END ") and s.endswith("busy=0")]
    assert end > begin
    report = dict(case=label, launch_edge=begin, idle_edge=end, device_cycles=end-begin,
                  core_events=core_count, device_events=device_count, device_event_sha256=observed_hash.hexdigest(),
                  probe_lines=probe_count, probe_sha256=digest(pending), inputs=inputs,
                  baseline_trace_sha256=digest(original), readback=readback)
    report_path = out / f"verify_{label}.json"
    pending_report = report_path.with_suffix(".json.part")
    pending_report.write_text(json.dumps(report, indent=2)+"\n")
    pending.replace(result)
    pending_report.replace(report_path)
    print(f"{label}: {end-begin:,} cycles, {device_count:,} matching legacy device events, "
          f"{probe_count:,} new probe lines.", flush=True)


def main(args):
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    old = args.previous.resolve()
    work = Path(os.environ.get("PROJECT20_WORK_ROOT", Path.home()/"cs254a/project20"))
    src = work/"kmu-placement-rtl/vortex"
    app = src/"build32-rtl-placement-system/tests/regression"/APP
    rtl = src/"build32-rtl-placement-dpi"
    observer = rtl/"fma-pipeline-observer"
    inputs = dict(kernel=digest(app/"kernel.vxbin"), host=digest(app/"spatial_gemm"),
                  config=digest(rtl/"sw/runtime/rtlsim_config.stamp"), observer=digest(observer/"librtlsim.so"),
                  baseline_observer=digest(rtl/"factorial-observer/librtlsim.so"))
    for key, lib in (("host_runtime", "libvortex.so"), ("driver", "libvortex-rtlsim.so")):
        inputs[key] = digest(observer/lib)
        assert inputs[key] == digest(rtl/"factorial-observer"/lib)
    manifest = hashes_from(old/"images.sha256")
    assert inputs["kernel"] == manifest[f"{APP}/kernel.vxbin"] and inputs["host"] == manifest[f"{APP}/spatial_gemm"]
    cases = [case for case in CASES if f"w{case[0]}e{case[1]}" in args.cases]
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        jobs = [pool.submit(run, case, app, observer, inputs, old, out, args.timeout) for case in cases]
        for job in jobs:
            job.result()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path, nargs="?", default=HERE/"results")
    p.add_argument("--previous", type=Path, default=HERE.parent/"eight_heavy56_ilp/results")
    labels = [f"w{w}e{e}" for w,e in CASES]
    p.add_argument("--cases", nargs="+", choices=labels, default=labels)
    p.add_argument("--jobs", type=int, choices=(1,2,3), default=3)
    p.add_argument("--timeout", type=int, default=7200, help="wall seconds per RTL process")
    args = p.parse_args()
    if args.timeout < 1 or len(set(args.cases)) != len(args.cases):
        p.error("choose a positive timeout and each case only once")
    main(args)
