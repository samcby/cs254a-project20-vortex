"""Run the same binaries and input seeds on all three mappings."""
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path
import subprocess
import sys

build,out=map(Path,sys.argv[1:3])
series=sys.argv[3]
def run(point):
    rounds,k,seed,mode=point
    app=build/"tests/regression"/f"balance-{series}-r{rounds}"
    name=f"r{rounds}_k{k}_s{seed}_{mode}"
    with (out/(name+".log")).open("wb") as log:
        subprocess.run(["./unified_eval",mode,str(k),str(seed),"stock"],cwd=app,
                       stdout=log,stderr=subprocess.STDOUT,timeout=600,check=True)
    return name

modes=("fused","split4","split8") if series!="base" else ("fused","split","split4")
points=product(map(int,sys.argv[4:]),(64,256),(1,2026),modes)
if series=="fine":
    points=(p for p in points if (p[0]<32)==(p[1]==64))
with ThreadPoolExecutor(max_workers=4) as pool:
    for name in pool.map(run,points):
        print(name,flush=True)

