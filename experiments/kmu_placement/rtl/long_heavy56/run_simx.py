"""Launch each length and mapping independently on the timing SimX backend."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import os
from pathlib import Path
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent
MAPPINGS = {"fused": ("fused", "4", "default"), "w4": ("split", "4", "0,1"),
            "w8": ("split", "8", "0,1")}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check(text, n, mapping):
    lines = text.splitlines()
    mode, warps, placement = MAPPINGS[mapping]
    half = n // 2
    split = mode == "split"
    def row(tag):
        one, = (s for s in lines if s.startswith(tag + " "))
        return dict(token.split("=", 1) for token in one.split()[1:])
    assert lines[-1] == "PASSED!"
    assert row("LAUNCH")["block_threads"] == ("256" if split else "128")
    assert row("HEAVY") == dict(fmas_per_element="56", post_warps=warps)
    assert row("PLACEMENT") == dict(requested=placement)
    prefix = row("PREFIX")
    assert prefix == dict(elements="8192", output_hash="11320451230734614460")
    flags = f"{n - 1},{n}" if split else "0,0"
    assert row("FLAGS") == dict(ready=flags, ack=flags)
    stage = row("STAGES")
    assert [int(stage[k]) for k in ("core0", "core1", "tiles0", "tiles1", "tcu0", "tcu1")] == [
        0, 1, n if split else half, n if split else half, (n if split else half) * 2048,
        0 if split else half * 2048]
    result = row("RESULT")
    assert result["mode"] == mode
    assert [int(result[k]) for k in ("M", "N", "K", "seed", "errors", "slot_errors", "flag_errors")] == [
        n * 16, 128, 256, 1, 0, 0, 0]
    assert int(result["cycles"]) > 0 and result["cycles"] == result["cycles1"]
    assert sum(int(result[k]) for k in ("positive", "negative", "zero")) == n * 2048
    if n == 8:
        assert result["output_hash"] == "10717481984264398632"
        if split:
            assert int(result["cycles"]) == {"w4": 271575, "w8": 259915}[mapping]
    return result["output_hash"], int(result["cycles"])


def run(n, mapping, app, runtime, out, hashes, timeout):
    mode, workers, placement = MAPPINGS[mapping]
    env = dict(os.environ, VORTEX_DRIVER="simx", LD_LIBRARY_PATH=str(runtime), P20_OUTPUT_TILES=str(n))
    for key in ("SIMX_FUNCTIONAL", "VORTEX_PROFILING", "KMU_TWO_TILES"):
        env.pop(key, None)
    pending = out / f"simx_{mapping}_t{n}.log.part"
    with tempfile.TemporaryDirectory(prefix="p20-long-simx-") as tmp, pending.open("wb") as log:
        (Path(tmp) / "kernel.vxbin").symlink_to(app / "kernel.vxbin")
        for name, value in hashes.items():
            log.write(f"INPUT {name}_sha256={value}\n".encode())
        log.flush()
        subprocess.run([app / "spatial_gemm", mode, "256", "1", workers, placement],
                       cwd=tmp, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=timeout, check=True)
    output_hash, cycles = check(pending.read_text(), n, mapping)
    pending.replace(pending.with_suffix(""))
    print(f"SimX {mapping} {n} tiles: {cycles:,} cycles", flush=True)
    return n, output_hash


def main(args):
    root = Path(os.environ.get("PROJECT20_WORK_ROOT", Path.home() / "cs254a/project20"))
    build = root / "kmu-placement-rtl/vortex/build32-rtl-placement-system"
    app = build / "tests/regression/spatial_gemm_long_heavy56"
    runtime = build / "sw/runtime"
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    hashes = dict(kernel=digest(app / "kernel.vxbin"), host=digest(app / "spatial_gemm"),
                  simx=digest(runtime / "libsimx.so"), simx_config=digest(runtime / "simx_config.stamp"))
    archived = HERE.parent / "eight_heavy56_w4/results/simx_w4.log"
    for key in ("kernel", "simx", "simx_config"):
        assert f"INPUT {key}_sha256={hashes[key]}" in archived.read_text().splitlines()
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        jobs = [pool.submit(run, n, name, app, runtime, out, hashes, args.timeout)
                for n in args.tiles for name in MAPPINGS]
        seen = {}
        for job in jobs:
            n, output_hash = job.result()
            assert seen.setdefault(n, output_hash) == output_hash


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path, nargs="?", default=HERE / "results")
    parser.add_argument("--tiles", type=int, nargs="+", default=[8, 16, 32, 64, 96, 128])
    parser.add_argument("--jobs", type=int, default=3)
    parser.add_argument("--timeout", type=int, default=3600, help="seconds per launch")
    args = parser.parse_args()
    if not 0 < args.jobs or not 0 < args.timeout or len(set(args.tiles)) != len(args.tiles) or any(
            n not in range(8, 129, 4) for n in args.tiles):
        parser.error("use unique tile counts divisible by four in [8,128], and positive jobs/timeout")
    main(args)
