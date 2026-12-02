"""Resolve residual unready cycles with the same intervention and a warp-matched mask."""
from collections import Counter, defaultdict
import csv
import gzip
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import tempfile

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(BASE))
from summarize import records,save
from bank_cost.analyze import Trace

build,out=map(Path,sys.argv[1:])
bank=BASE/"bank_cost/results"
rows=[]
for slots in (1,2):
    name=f"s{slots}_focus_m2"
    app=build/"tests/regression"/("unified_eval_two" if slots==2 else "unified_eval")
    assert hashlib.sha256((app/"kernel.vxbin").read_bytes()).hexdigest()==(
        BASE/f"step_cost/results/slots{slots}.sha256").read_text().split()[0]
    ref=Trace(bank/(name+".events.gz"))
    first,last,silent=ref.step(10,7)
    reasons=defaultdict(int)
    with tempfile.TemporaryFile() as stream,(out/(name+".log")).open("wb") as log:
        subprocess.run(["./unified_eval","intra","256","1","observed"],cwd=app,
             env=dict(os.environ,BANK_MODE="2",BANK_TRIGGER=str(first)),stderr=stream,stdout=log,check=True)
        stream.seek(0)
        with gzip.open(bank/(name+".events.gz"),"rb") as original:
            for line in stream:
                if not line.startswith(b"reason "):
                    assert original.readline()==line
                    continue
                _,t,w,mask=line.split()
                reasons[int(t),int(w)]=int(mask)
            assert not original.readline()
    assert records(bank/(name+".log"))==records(out/(name+".log"))
    counts=Counter()
    waitsets={w:set(ref.waits[w]) for w in range(4)}
    for t in sorted(silent):
        mask=0
        for w,wait in waitsets.items():
            if t in wait:
                mask |= reasons[t,w]
        assert mask
        counts[mask]+=1
    rows.append(dict(slots=slots,first=first,last=last,silent=len(silent),
                     **{f"mask{m}":counts[m] for m in range(1,8)}))
save(out/"residual.csv",rows)
print(rows)

