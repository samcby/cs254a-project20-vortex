"""Replay the original 56-FMA SimX device image/input on the two-core RTL backend."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import os
from pathlib import Path
import subprocess
import tempfile
import time

HERE = Path(__file__).resolve().parent
ARCHIVE = HERE.parents[3] / "unified_evaluation/tile_stream/dense/results"
SHA = (ARCHIVE / "kernel.sha256").read_text().split()[0]


def digest(file):
    sha = hashlib.sha256()
    with file.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1048576), b""):
            sha.update(chunk)
    return sha.hexdigest()


def host_validation(lines):
    row, = [s for s in lines if s.startswith("VERIFY ")]
    if lines[-1] != "PASSED!":
        raise ValueError("Host verification did not complete")
    return row


def replay(paths, header, out, size, mode, timeout):
    app, obs = paths
    target = out / f"n{size}_s1_{mode}_rtl.log"
    pending = target.with_suffix(".log.part")
    if target.is_file():
        previous = target.read_text()
        if previous.startswith(header) and host_validation(previous.splitlines()):
            return f"Checked previous {target.name}"
        raise ValueError(f"Input mismatch in {target}")
    gold = (ARCHIVE / f"n{size}_s1_{mode}_stock.log").read_text().splitlines()
    env = dict(os.environ, VORTEX_DRIVER="rtlsim", LD_LIBRARY_PATH=str(obs))
    for name in ("VORTEX_PROFILING", "SIMX_FUNCTIONAL", "VORTEX_CP_POLL_TIMEOUT_S"):
        env.pop(name, None)
    start = time.monotonic()
    with tempfile.TemporaryDirectory(prefix=f"p20-original-{size}-{mode}-") as work:
        (Path(work) / "kernel.vxbin").symlink_to(app / "kernel.vxbin")
        with pending.open("w") as stream:
            stream.write(header)
            stream.flush()
            subprocess.run(["stdbuf", "-oL", "-eL", app/"unified_eval", mode, "256", "1", "stock", str(size)],
                           cwd=work, env=env, stdout=stream, stderr=subprocess.STDOUT, timeout=timeout, check=True)
    lines = pending.read_text().splitlines()
    if host_validation(lines) != host_validation(gold):
        raise ValueError(f"RTL host result differs from SimX in {pending}")
    begin, = [int(s.split()[1]) for s in lines if s.startswith("RUN_BEGIN ")]
    end, = [int(s.split()[1]) for s in lines if s.startswith("RUN_END ") and s.endswith("busy=0")]
    counts = [dict(x.split("=") for x in s.split()[1:]) for s in lines if s.startswith("LONG_TILE ")]
    assert len(counts) == size and end > begin
    for i, item in enumerate(counts):
        assert int(item["tile"]) == i and int(item["count"]) == 64
        assert int(item["core_mask"]) == (2 if mode == "split8" else 1 << (i % 2))
        assert begin <= int(item["first"]) <= int(item["last"]) < end
    elapsed = time.monotonic() - start
    pending.replace(target)
    return f"{mode}, {size} tiles: {end-begin:,} RTL cycles in {elapsed:.1f}s"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tiles", nargs="+", type=int, default=[96, 128, 64, 92])
    parser.add_argument("--modes", nargs="+", choices=["fused", "split8"], default=["fused", "split8"])
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--timeout", type=int, default=86400)
    parser.add_argument("--out", type=Path, default=HERE/"results")
    parser.add_argument("--observer", type=Path,
                        help="Use an independently validated relink of the same generated RTL")
    args = parser.parse_args()
    if args.jobs <= 0 or args.timeout <= 0 or len(set(args.modes)) != len(args.modes) or len(set(args.tiles)) != len(args.tiles):
        parser.error("Select distinct cases, positive timeout and jobs")
    if any(n not in range(64, 129, 4) for n in args.tiles):
        parser.error("Original dense sweep uses 64..128 tiles, step 4")
    work = Path(os.environ.get("PROJECT20_WORK_ROOT", Path.home()/"cs254a/project20"))
    app = work/"kmu-placement-v3/vortex/build32-unified-tile-stream/tests/regression/tile-stream-r56-rtl"
    rtl = work/"kmu-placement-rtl/vortex/build32-rtl-placement-dpi"
    obs = args.observer.resolve() if args.observer else rtl/"long-observer"
    hashes = {name: digest(path) for name,path in [
        ("kernel", app/"kernel.vxbin"), ("host", app/"unified_eval"),
        ("observer", obs/"librtlsim.so"), ("config", rtl/"sw/runtime/rtlsim_config.stamp")]}
    assert hashes["kernel"] == SHA
    args.out.mkdir(parents=True, exist_ok=True)
    header = "".join(f"INPUT {name}_sha256={value}\n" for name, value in hashes.items())
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        jobs = [pool.submit(replay, (app, obs), header, args.out, size, mode, args.timeout)
                for size in args.tiles for mode in args.modes]
        for job in as_completed(jobs):
            print(job.result(), flush=True)


if __name__ == "__main__":
    main()
