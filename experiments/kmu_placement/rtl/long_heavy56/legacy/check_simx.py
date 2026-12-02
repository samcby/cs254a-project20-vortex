"""Check stock timing SimX with the exact host/image being used for RTL."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import subprocess
import tempfile

from run import ARCHIVE, HERE, SHA, digest, host_validation


def replay(case):
    size, mode, work, out = case
    root = work / "kmu-placement-v3/vortex"
    app = root / "build32-unified-tile-stream/tests/regression/tile-stream-r56-rtl"
    runtime = root / "build32-spatial-gemm/sw/runtime"
    assert digest(app/"kernel.vxbin") == SHA
    env = dict(os.environ, VORTEX_DRIVER="simx", LD_LIBRARY_PATH=str(runtime))
    for name in ("VORTEX_PROFILING", "SIMX_FUNCTIONAL", "VORTEX_CP_POLL_TIMEOUT_S"):
        env.pop(name, None)
    with tempfile.TemporaryDirectory(prefix="p20-original-simx-") as directory:
        (Path(directory)/"kernel.vxbin").symlink_to(app/"kernel.vxbin")
        result = subprocess.run([app/"unified_eval", mode, "256", "1", "stock", str(size)],
                                env=env, cwd=directory, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, check=True, text=True, timeout=3600)
    reference = (ARCHIVE / f"n{size}_s1_{mode}_stock.log").read_text().splitlines()
    observed = result.stdout.splitlines()
    if host_validation(reference) != host_validation(observed):
        raise ValueError(f"Different host result for {size}/{mode}")
    for prefix in ("STAGE ", "BALANCE "):
        assert [r for r in observed if r.startswith(prefix)] == [r for r in reference if r.startswith(prefix)]
    (out / f"n{size}_s1_{mode}_simx.log").write_text(result.stdout)
    return f"{size} {mode}: stock SimX hash, placement, cycles, waits and counters match"


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tiles", nargs="+", type=int, default=[64, 92, 96, 128])
    p.add_argument("--jobs", type=int, default=2)
    p.add_argument("--out", type=Path, default=HERE/"results")
    args = p.parse_args()
    if args.jobs < 1 or any(n not in range(64, 129, 4) for n in args.tiles):
        p.error("Choose a positive worker count and supported dense sizes (64..128, step four)")
    args.out.mkdir(exist_ok=True, parents=True)
    work = Path(os.environ.get("PROJECT20_WORK_ROOT", Path.home() / "cs254a/project20"))
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        for message in pool.map(replay, [(n, m, work, args.out) for n in args.tiles for m in ("fused", "split8")]):
            print(message, flush=True)
