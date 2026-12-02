"""Attribute the original tile-boundary windows using synchronized SimX timestamps."""
import argparse
from collections import defaultdict
import csv
import gzip
from pathlib import Path
import sys

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))
from summarize import records, require, save


def read_events(path):
    data = defaultdict(list)
    with gzip.open(path, "rt") as f:
        for line in f:
            kind, t, core, warp = line.split()
            data[kind, int(core), int(warp)].append(int(t))
    return data


def analyze(root):
    ref = BASE / "results/observed"
    for name in ("effective.txt", "kernel.sha256"):
        require((ref/name).read_text().split() == (root/name).read_text().split(), name)
    with (BASE/"activity/results/phases.csv").open() as stream:
        prev = {(int(r["K"]),r["mode"],int(r["seed"]),int(r["core"])):r for r in csv.DictReader(stream)}
    tiles, windows, totals = [], [], []
    for k in (64,256):
        for seed in (1,2026):
            for mode in ("fused","intra"):
                stem = f"{mode}_k{k}_s{seed}"
                stage, verify = records(root/(stem+".log"))
                require((stage,verify) == records(ref/(stem+".log")), stem)
                require(all(v == 0 for a,v in verify.items() if a.endswith("errors")),stem)
                events = read_events(root/(stem+".events.gz"))
                end = stage[0]["cycles"]
                require(max(events["flush_end",0,0]) == end,stem)
                for core in (0,1):
                    refphase = prev[k,mode,seed,core]
                    common = dict(K=k,seed=seed,mode=mode,core=core)
                    def stamps(kind, warp, count):
                        ts = events[kind,core,warp]
                        require(len(ts) == count and ts == sorted(ts),
                                f"{stem} core{core} {kind} warp{warp}: {len(ts)} expected {count}")
                        return ts

                    # One output tile per warp occupies (K / 16) WGMMA steps of 32 useful issues.
                    issues = [stamps("tcu",w,8*2*k) for w in range(4)]
                    first = [min(ts[j*2*k] for ts in issues) for j in range(8)]
                    last = [max(ts[(j+1)*2*k-1] for ts in issues) for j in range(8)]
                    service, reuse, drain, partial = set(), set(), set(), set()
                    if mode == "intra":
                        pubs = [stamps("ready",w,8) for w in range(4)]
                        wants = [stamps("free",w,8) for w in range(4)]
                        consumer_ready = stamps("ready",5,8)
                        released = stamps("free",5,8)
                        starts = stamps("begin",5,128)
                        sends = stamps("store_send",5,128)
                        issued = stamps("store_issue",5,128)
                        for j in range(8):
                            pub = max(ts[j] for ts in pubs)
                            begin, done = starts[16*j], sends[16*j+15]
                            free = released[j]
                            earliest, latest = min(ts[j] for ts in wants), max(ts[j] for ts in wants)
                            require(last[j] <= pub and max(pub,consumer_ready[j]) <= begin <= issued[16*j+15]
                                    <= done <= free <= end,stem)
                            if j < 7:
                                require(free < max(ts[j+1] for ts in pubs), stem)
                            service.update(range(begin,done))
                            all_wait = range(latest,free)
                            (drain if j == 7 else reuse).update(all_wait)
                            partial.update(range(earliest,min(latest,free)))
                            tiles.append(dict(**common,tile=2*j+core,ordinal=j,last_tcu=last[j],
                                gemm_publish=pub,consumer_ready_arrival=consumer_ready[j],relu_begin=begin,
                                last_store_issue=issued[16*j+15],relu_last_store_send=done,
                                consumer_release=free,first_producer_requests_slot=earliest,
                                all_producers_request_slot=latest,free_barrier_opens=max(latest,free),
                                service_cycles=done-begin,wait_all=max(0,free-latest),
                                wait_any=max(0,free-earliest),wait_type="drain" if j==7 else "reuse"))
                    else:
                        for w in range(4):
                            starts, sends = stamps("begin",w,8), stamps("store_send",w,8)
                            issued = stamps("store_issue",w,8)
                            for a,b,c in zip(starts,issued,sends):
                                require(a <= b <= c <= end,stem)
                                service.update(range(a,c))
                    summary = {}
                    for j in range(8):
                        name = "tail" if j == 7 else "switch"
                        a,b = last[j]+1, end if j == 7 else first[j+1]
                        window = set(range(a,b))
                        waits = reuse & window
                        activation = service & window
                        fields = dict(cycles=b-a,reuse_all=len(waits),
                            relu_outside_reuse=len(activation-waits),
                            remaining=len(window-(waits|activation)),
                            relu_in_reuse=len(activation & waits),
                            final_drain_all=len(drain & window),
                            final_drain_in_relu=len(drain & activation),
                            some_but_not_all_wait=len(partial & window))
                        require(sum(fields[q] for q in ("reuse_all","relu_outside_reuse","remaining")) == b-a,stem)
                        windows.append(dict(**common,tile=2*j+core,window=name,begin=a,end=b,**fields))
                        if name not in summary:
                            summary[name] = dict.fromkeys(fields,0)
                        for key,val in fields.items():
                            summary[name][key] += val
                    for name, prior in (("switch","between_tile_gaps"),("tail","after_last")):
                        require(summary[name]["cycles"] == int(refphase[prior]),stem+" window mismatch")
                        totals.append(dict(**common,window=name,**summary[name]))
    for table in (tiles,windows,totals):
        def per_seed(seed):
            return [{k:v for k,v in row.items() if k != "seed"} for row in table if row["seed"] == seed]
        require(per_seed(1) == per_seed(2026), "seed comparison")
    save(root/"tiles.csv",tiles)
    save(root/"windows.csv",windows)
    save(root/"totals.csv",totals)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results",type=Path)
    analyze(parser.parse_args().results)

