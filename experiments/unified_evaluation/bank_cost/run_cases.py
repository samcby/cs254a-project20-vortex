"""Run matched interventions from the original step or tile entry state on core 0."""
import csv
import gzip
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

build, out = map(Path, sys.argv[1:])
base = Path(__file__).resolve().parents[1]/"step_cost/results"
with (base/"steps.csv").open() as f:
    steps = {(int(r["slots"]),int(r["tile"]),int(r["k_step"])):int(r["first"])
             for r in csv.DictReader(f) if r["core"]=="0" and r["seed"]=="1"}
for slots in (1,2):
    app = build/"tests/regression"/("unified_eval" if slots==1 else "unified_eval_two")
    binary = app/"kernel.vxbin"
    assert hashlib.sha256(binary.read_bytes()).hexdigest()==(base/f"slots{slots}.sha256").read_text().split()[0]
    cases = [("baseline",0,0)]
    for label,t,k in (("tile8",8,0),("tile10",10,0),("focus",10,7)):
        for mode in (1,2):
            cases.append((label,mode,steps[slots,t,k]))
    for label,mode,stamp in cases:
        name=f"s{slots}_{label}_m{mode}"
        env=dict(os.environ,BANK_MODE=str(mode),BANK_TRIGGER=str(stamp))
        with tempfile.TemporaryFile() as trace, (out/(name+".log")).open("wb") as log:
            subprocess.run(["./unified_eval","intra","256","1","observed"],cwd=app,env=env,
                           stdout=log,stderr=trace,check=True,timeout=240)
            trace.seek(0)
            with gzip.open(out/(name+".events.gz"),"wb",compresslevel=3) as zipped:
                shutil.copyfileobj(trace,zipped)
        print(name,flush=True)

