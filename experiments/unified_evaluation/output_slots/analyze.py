"""Compare producer reuse stalls and final drain on the same per-core clock."""
from pathlib import Path
from collections import defaultdict
import argparse
import csv
import gzip
import sys

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(BASE))
from summarize import records, save, require


def read_trace(path):
    by_key = defaultdict(list)
    with gzip.open(path,"rt") as stream:
        for line in stream:
            kind,t,c,w = line.split()
            by_key[kind,int(c),int(w)].append(int(t))
    return by_key


def analyze(root):
    prior = BASE/"handoff/results"
    with (prior/"tiles.csv").open() as stream:
        previous = {(int(r["K"]),int(r["seed"]),int(r["core"]),int(r["ordinal"])):r
                    for r in csv.DictReader(stream)}
    require((root/"effective.txt").read_bytes() == (prior/"effective.txt").read_bytes(),"hardware")
    require((root/"slots1.sha256").read_text() == (prior/"kernel.sha256").read_text(),"control binary")
    require((root/"slots1.sha256").read_text() != (root/"slots2.sha256").read_text(),"treatment binary")
    tiles, totals = [], []
    for k in (64,256):
        for slots in (1,2):
            for seed in (1,2026):
                stem = f"slots{slots}_k{k}_s{seed}"
                (stage,), verify = records(root/(stem+".log"))
                (control,), checked = records(prior/f"intra_k{k}_s{seed}.log")
                require(verify == checked and all(v == 0 for key,v in verify.items() if key.endswith("errors")),stem)
                for key in ("useful0","useful1","transfers"):
                    require(stage[key] == control[key],stem+" "+key)
                if slots == 1:
                    require(stage == control,stem+" control counters")
                ev = read_trace(root/(stem+".events.gz"))
                cycles = stage["cycles"]
                require(max(ev["end",0,0]) == cycles,stem+" clock")
                for core in (0,1):
                    shared = dict(K=k,slots=slots,seed=seed,core=core)
                    active = [ev["tcu",core,w] for w in range(4)]
                    require(all(len(ts)==16*k and ts==sorted(ts) for ts in active),stem+" TCU events")
                    first_tcu = [min(ts[j*2*k] for ts in active) for j in range(8)]
                    last_tcu = [max(ts[(j+1)*2*k-1] for ts in active) for j in range(8)]
                    def barrier(base,w,j):
                        ts = ev[f"bar{base+j%slots}",core,w]
                        require(len(ts)==8//slots and ts == sorted(ts),stem+" barrier count")
                        return ts[j//slots]
                    waits, publications, releases, requests, arrivals, opens = [], [], [], [], [], []
                    for j in range(8):
                        pub = max(barrier(4,w,j) for w in range(4))
                        ack = barrier(6,5,j)
                        request = [barrier(6,w,j) for w in range(4)]
                        first,last = min(request),max(request)
                        wait = max(0,ack-last)
                        opened = max(ack,last)
                        tcu = last_tcu[j]
                        require(tcu <= pub <= ack <= cycles and barrier(4,5,j) <= ack,stem)
                        if j >= slots:
                            require(opens[j-slots] <= pub,stem+" overwritten slot")
                        if j:
                            require(releases[-1] < ack and opens[-1] <= last,stem+" barrier order")
                        waits.append(wait)
                        publications.append(pub)
                        releases.append(ack)
                        requests.append(last)
                        arrivals.append(first)
                        opens.append(opened)
                        if slots == 1:
                            ref = previous[k,seed,core,j]
                            require(all(int(ref[key]) == v for key,v in dict(last_tcu=tcu,gemm_publish=pub,
                                consumer_release=ack,all_producers_request_slot=last,wait_all=wait).items()),stem)
                    for j in range(8):
                        blocked = j-slots
                        tiles.append(dict(**shared,tile=core+2*j,ordinal=j,slot=j%slots,
                            prior_tile=core+2*blocked if blocked>=0 else "",
                            wait_before_writing=waits[blocked] if blocked>=0 else 0,
                            first_tcu=first_tcu[j],last_tcu=last_tcu[j],
                            gemm_publish=publications[j],consumer_release=releases[j],
                            free_request_first_producer=arrivals[j],free_request_last_producer=requests[j],
                            free_barrier_opens=opens[j],wait_on_this_tile_release=waits[j],
                            release_use="reuse" if j<8-slots else "drain"))
                    start = 8-slots
                    reuse = sum(waits[:start])
                    drain = sum(waits[start:])
                    span = opens[-1]-requests[start]
                    require(requests[start] >= publications[-1] and 0 <= drain <= span,stem+" drain")
                    gaps = sum(b-a-1 for a,b in zip(last_tcu,first_tcu[1:]))
                    tile_spans = sum(b-a+1 for a,b in zip(first_tcu,last_tcu))
                    tail = cycles-last_tcu[-1]-1
                    require(first_tcu[0]+tile_spans+gaps+tail==cycles,stem+" partition")
                    totals.append(dict(**shared,cycles=cycles,reuse_wait=reuse,drain_wait=drain,
                        drain_span=span,other=cycles-reuse-drain,
                        before_first_tcu=first_tcu[0],tile_tcu_spans=tile_spans,
                        between_tile_gaps=gaps,last_tcu_tail=tail,
                        last_publish_to_release=releases[-1]-publications[-1],
                        last_release_to_end=cycles-releases[-1],output_hash=verify["hash"]))
    for dataset in (tiles,totals):
        def comparable(seed):
            return [{key:v for key,v in r.items() if key not in ("seed","output_hash")}
                    for r in dataset if r["seed"]==seed]
        require(comparable(1)==comparable(2026),"seed-dependent timing")
    save(root/"tiles.csv",tiles)
    save(root/"totals.csv",totals)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    analyze(parser.parse_args().root)

