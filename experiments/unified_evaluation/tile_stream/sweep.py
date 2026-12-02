"""Run stock and traced SimX independently for the same kernel and host inputs."""
import itertools
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

app, stock, trace, out = map(Path, sys.argv[1:5])
sizes = tuple(map(int, sys.argv[5:])) or (16, 32, 64, 128)
def run(case):
    tiles, seed, mode, profile = case
    runtime = stock if profile == "stock" else trace
    env = dict(os.environ, VORTEX_DRIVER="simx",
               LD_LIBRARY_PATH=f"{runtime}/sw/runtime:" + os.getenv("LD_LIBRARY_PATH", ""))
    log = out / f"n{tiles}_s{seed}_{mode}_{profile}.log"
    with log.open("w") as stream:
        result = subprocess.run(["./unified_eval", mode, "256", str(seed), "stock", str(tiles)],
                                env=env, cwd=app, stdout=stream, stderr=subprocess.STDOUT,
                                timeout=900)
    if result.returncode or "PASSED!" not in log.read_text().splitlines():
        raise RuntimeError(f"{log}: exit {result.returncode}")
    print(log.name, flush=True)

modes = ("fused", "split8")
if os.getenv("TILE_STREAM_SERIES") == "mapping_compare":
    modes += ("intra1", "intra2")
cases = itertools.product(sizes, (1, 2026), modes, ("stock", "trace"))
with ThreadPoolExecutor(max_workers=int(os.environ.get("TILE_STREAM_JOBS", "4"))) as pool:
    for _ in pool.map(run, cases):
        pass
