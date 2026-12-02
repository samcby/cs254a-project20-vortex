"""Match K steps by output ordinal and per-warp instruction order on both cores."""
import argparse
import csv
from pathlib import Path
import sys

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))
from output_slots.analyze import read_trace
from summarize import records, require, save

PARTS = ("to_compute_arrival", "loader_after_compute", "dxa_pending", "after_open",
         "issue_cycles", "no_issue_tbuf", "no_issue_other")
METRICS = PARTS + ("step_cost", "gap", "span", "worker_busy", "both_transfers_latency",
                  "pending_while_worker_busy", "next_input_busy_in_span", "tbuf_with_consumer",
                  "consumer_in_span", "tbuf_with_dxa")


def analyze(root):
    prior = BASE/"output_slots/results"
    with (prior/"totals.csv").open() as f:
        refs = {(int(r["core"]),int(r["slots"]),int(r["seed"])):r for r in csv.DictReader(f) if r["K"]=="256"}
    for file in ("effective.txt","slots1.sha256","slots2.sha256"):
        require((root/file).read_bytes()==(prior/file).read_bytes(),file)
    steps = []
    for slots in (1,2):
        for seed in (1,2026):
            stem = f"slots{slots}_k256_s{seed}"
            rec = records(root/(stem+".log"))
            require(rec == records(prior/(stem+".log")),stem)
            (stage,), verify = rec
            require(all(v == 0 for k,v in verify.items() if k.endswith("errors")),stem)
            ev = read_trace(root/(stem+".events.gz"))
            old = read_trace(prior/(stem+".events.gz"))
            require(all(ev[key]==vals for key,vals in old.items()),stem+" reference timing")
            total_busy = 0
            for core in (0,1):
                def timed(kind,detail,count):
                    ts = ev[kind,core,detail]
                    require(len(ts)==count and ts==sorted(ts),f"{stem} core{core} {kind}:{detail}")
                    return ts
                issues = [timed("tcu",w,4096) for w in range(4)]
                waits = set().union(*(ev["tbuf_wait",core,w] for w in range(4)))
                consumer = set()
                for j in range(8):
                    n,idx = j%slots,j//slots
                    ready = max(timed(f"bar{4+n}",w,8//slots)[idx] for w in (0,1,2,3,5))
                    release = timed(f"bar{6+n}",5,8//slots)[idx]
                    require(ready < release,stem+" consumer phase")
                    consumer.update(range(ready,release))
                xfers = []
                for i in range(128):
                    slot, nth = i%2, i//2
                    a = timed("start",slot,128)[2*nth:2*nth+2]
                    b = timed("finish",slot,128)[2*nth:2*nth+2]
                    require(a[0]<b[0]<=a[1]<b[1],stem)
                    xfers.append(set(range(a[0],b[0]))|set(range(a[1],b[1])))
                busy = set.union(*xfers)
                total_busy += len(busy)
                require(len(busy)==sum(map(len,xfers)),stem+" worker overlap")
                tile_start = prev_last = None
                subtotal = 0
                for i in range(128):
                    slot,nth = i%2,i//2
                    arrivals = [timed("arr",slot*8+w,64)[nth] for w in range(5)]
                    opened = timed("open",slot,64)[nth]
                    notify = timed("notify",slot,128)[2*nth+1]
                    compute, loader = max(arrivals[:4]),arrivals[4]
                    require(opened == max(compute,loader,notify),stem+" input readiness")
                    samples = [ts[32*i:32*i+32] for ts in issues]
                    issued = set().union(*samples)
                    first,last = min(issued),max(issued)
                    require(opened<=first and (not i or prev_last<first),stem)
                    if i%16==0:
                        tile_start=first
                    # K0's leading gap is outside the measured tile. Clip every
                    # boundary, since an input can be prefetched in the previous step.
                    start = first if i%16==0 else prev_last+1
                    c = max(start,compute)
                    l = max(c,loader)
                    ready = max(l,opened)
                    span = set(range(first,last+1))
                    gap = first-start
                    silent = span-issued
                    parts = dict(to_compute_arrival=c-start, loader_after_compute=l-c,
                        dxa_pending=ready-l,after_open=first-ready,issue_cycles=len(issued),
                        no_issue_tbuf=len(silent & waits),no_issue_other=len(silent-waits))
                    require(sum(parts.values())==last+1-start,stem+" partition")
                    row = dict(core=core,tile=2*(i//16)+core,k_step=i%16,slots=slots,seed=seed,
                        first=first,last=last,first_relative=first-tile_start,last_relative=last-tile_start,
                        **{f"warp{w}_first_offset":ts[0]-first for w,ts in enumerate(samples)},
                        **{f"warp{w}_last_offset":ts[-1]-first for w,ts in enumerate(samples)},
                        compute_arrived=compute,loader_arrived=loader,last_notify=notify,barrier_open=opened,
                        dxa_first_start=min(xfers[i]),dxa_last_finish=max(xfers[i])+1,
                        **parts, step_cost=last+1-start,gap=gap,span=len(span),
                        worker_busy=len(xfers[i]),both_transfers_latency=max(xfers[i])+1-min(xfers[i]),
                        pending_while_worker_busy=len(xfers[i] & set(range(l,ready))),
                        consumer_in_span=len(span & consumer),tbuf_with_consumer=len(silent & waits & consumer),
                        tbuf_with_dxa=len(silent & waits & busy),
                        next_input_busy_in_span=len(span & xfers[i+1]) if i<127 else 0)
                    steps.append(row)
                    subtotal += row["step_cost"]
                    prev_last=last
                require(subtotal==int(refs[core,slots,seed]["tile_tcu_spans"]),stem+" tile sum")
            require(total_busy==stage["worker_cycles"],stem+" worker cycles")
    def without_seed(seed):
        return [{k:v for k,v in row.items() if k!="seed"} for row in steps if row["seed"]==seed]
    require(without_seed(1)==without_seed(2026),"seed timing")
    indexed = {(r["core"],r["tile"],r["k_step"],r["slots"]):r for r in steps if r["seed"]==1}
    deltas, tiles = [], []
    for core in (0,1):
        for tile in range(core,16,2):
            group=[]
            for k in range(16):
                single,dual = [indexed[core,tile,k,s] for s in (1,2)]
                row=dict(core=core,tile=tile,k_step=k,
                    **{f"{key}_delta":dual[key]-single[key] for key in METRICS})
                group.append(row)
            tiles.append(dict(core=core,tile=tile,**{key:sum(r[key] for r in group)
                              for key in group[0] if key.endswith("_delta")}))
            deltas.extend(group)
    save(root/"steps.csv",steps)
    save(root/"step_deltas.csv",deltas)
    save(root/"tile_deltas.csv",tiles)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    analyze(parser.parse_args().root)

