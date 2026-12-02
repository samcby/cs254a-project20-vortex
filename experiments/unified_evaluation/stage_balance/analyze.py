"""Audit hardware, work, placement and output; compare within each binary and seed."""
import csv
from itertools import product
from pathlib import Path
import sys
BASE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(BASE))
from summarize import records, require, save

def collect(root, series, rounds, modes, sizes=(64,256)):
    require((root/"effective.txt").read_bytes()==(BASE/"results/stock/effective.txt").read_bytes(),"hardware")
    rows=[]
    for r,k,seed in product(rounds,sizes,(1,2026)):
        binary=(root/f"r{r}.sha256").read_text().split()[0]
        group=[]
        for mode in modes:
            path=root/f"r{r}_k{k}_s{seed}_{mode}.log"
            (stage,),check=records(path)
            require(check["K"]==k and check["seed"]==seed and check["mode"]==mode and
                    stage["name"]==mode and all(v==0 for key,v in check.items() if key.endswith("errors")),path)
            balance,=[line for line in path.read_text().splitlines() if line.startswith("BALANCE ")]
            work={key:int(v) for key,v in (s.split("=") for s in balance.split()[1:])}
            require(work["rounds"]==r and stage["transfers"]==2*16*(k//16),path)
            fused=mode=="fused"
            n=8 if fused else 16
            require((check["core0"],check["core1"],check["tiles0"],check["tiles1"])==(0,1,n,n),path)
            require((stage["tcu0"],stage["tcu1"])==((64*k,64*k) if fused else (128*k,0)),path)
            if r==0:
                _,original=records(BASE/f"results/stock/fused_k{k}_s{seed}.log")
                require(original["hash"]==check["hash"],path)
            group.append(dict(series=series,rounds=r,K=k,seed=seed,mode=mode,binary=binary,
                cycles=stage["cycles"],producer_wait=work["producer_wait"],consumer_wait=work["consumer_wait"],
                dram_requests=stage["reads"]+stage["writes"],output_hash=check["hash"]))
        require(len({row["output_hash"] for row in group})==1,"mapping outputs")
        baseline=next(row["cycles"] for row in group if row["mode"]=="fused")
        for row in group:
            row.update(fused_cycles=baseline,extra_cycles=row["cycles"]-baseline,
                       speedup=round(baseline/row["cycles"],6))
        rows.extend(group)
    for r,k,m in product(rounds,sizes,modes):
        pair=[row for row in rows if (row["rounds"],row["K"],row["mode"])==(r,k,m)]
        require(len(pair)==2 and all(pair[0][key]==pair[1][key] for key in
                ("cycles","producer_wait","consumer_wait","dram_requests")),"seed timing")
        require(pair[0]["output_hash"]!=pair[1]["output_hash"],"seed inputs")
    return rows

if __name__=="__main__":
    here=Path(__file__).resolve().parent
    base,wide,fine=(map(Path,sys.argv[1:]) if len(sys.argv)>1 else (here/"results",here/"wide",here/"fine"))
    data=collect(base,"base",(0,1,4,8,16,32,64),("fused","split","split4"))
    data+=collect(wide,"wide",(0,4,8,12,16,24,32,40,48,56,64,80,96,128),("fused","split4","split8"))
    for k,rounds in ((64,(9,10,11,13,14,15)),(256,(46,47,*range(49,56),*range(57,64)))):
        data+=collect(fine,"fine",rounds,("fused","split4","split8"),(k,))
    save(base/"comparisons.csv",data)
    for k in (64,256):
        for mode in ("split","split4","split8"):
            pts=[row for row in data if row["K"]==k and row["seed"]==1 and row["mode"]==mode]
            best=max(pts,key=lambda x:x["speedup"])
            print(k,mode,"best",best["rounds"],best["speedup"],"winning rounds",sorted({
                v["rounds"] for v in pts if v["speedup"]>1}))

