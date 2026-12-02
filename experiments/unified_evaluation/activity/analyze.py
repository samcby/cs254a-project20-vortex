"""Validate the sparse SimX traces and reconstruct per-core and device timelines."""
import argparse
from collections import defaultdict
import gzip
from pathlib import Path
import sys

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))
from summarize import records, require, save


def read_trace(path):
    events = defaultdict(list)
    with gzip.open(path, "rt") as f:
        for line in f:
            kind, stamp, core, detail = line.split()
            events[kind].append((int(stamp), int(core), int(detail)))
    return events


def metrics(dxa, issues, moves, cycles):
    tcu = set(issues)
    both = dxa & tcu
    return dict(dxa=len(dxa), tcu=len(tcu), both=len(both),
                dxa_only=len(dxa - tcu), tcu_only=len(tcu - dxa),
                neither=cycles-len(dxa | tcu), move=len(moves),
                move_and_issue=len(moves & tcu))


def analyze(root):
    ref = BASE / "results/observed"
    for file in ("effective.txt", "kernel.sha256"):
        require((root/file).read_text().split() == (ref/file).read_text().split(), file)
    summaries, phases, bins = [], [], []
    for k in (64, 256):
        for mode in ("fused", "intra"):
            for seed in (1, 2026):
                stem = f"{mode}_k{k}_s{seed}"
                rec = records(root / (stem + ".log"))
                require(rec == records(ref / (stem + ".log")), stem + ": baseline mismatch")
                (counter,), check = rec
                require(all(v == 0 for key,v in check.items() if key.endswith("errors")), stem)
                cycles = counter["cycles"]
                events = read_trace(root / (stem + ".events.gz"))
                # One launch per process, with the same MCYCLE boundary as the parent experiment.
                end = max(t for t,_,_ in events["flush_end"])
                origin = end - cycles
                require(origin in [t for t,_,_ in events["reset"]], stem + ": time origin")
                flush = list(zip(sorted(t for t,_,_ in events["flush_start"]),
                                 sorted(t for t,_,_ in events["flush_end"])))
                require(flush and all(a <= b for a,b in flush) and all(
                    x[1] == y[0] for x,y in zip(flush,flush[1:])), stem + ": flush boundary")
                flush_cycles = end - flush[0][0]
                dsets, tsets, msets = [], [], []
                ntransfers = 0
                common = dict(K=k, mode=mode, seed=seed, cycles=cycles)
                for core in (0, 1):
                    def selected(kind):
                        return [(t-origin, detail) for t, c, detail in events[kind] if c == core]
                    starts = sorted(t for t,_ in selected("start"))
                    ends = sorted(t for t,_ in selected("finish"))
                    require(len(starts) == len(ends) and all(
                        0 <= a < b <= lim <= cycles
                        for a,b,lim in zip(starts, ends, starts[1:] + [cycles])), stem + ": transfers")
                    ntransfers += len(starts)
                    dxa = {t for a,b in zip(starts, ends) for t in range(a,b)}
                    issues = selected("issue")
                    require(len(issues) == counter[f"useful{core}"], stem + ": issue count")
                    tcu = {t for t,_ in issues}
                    moves = {t for t,_ in selected("read") + selected("write")}
                    require(all(0 <= t < cycles for t in tcu | moves), stem)
                    summaries.append(dict(**common, scope=f"core{core}", **metrics(dxa,tcu,moves,cycles)))
                    dsets.append(dxa)
                    tsets.append(tcu)
                    msets.append(moves)

                    # Within each of four compute warps, program order names the K step.
                    # 16-wide K tiles; each warp fires 32 non-setup uops per WGMMA.
                    warps = defaultdict(list)
                    for t,w in issues:
                        warps[w].append(t)
                    steps = 8 * (k//16)
                    require(len(warps) == 4 and all(len(ts) == 32*steps for ts in warps.values()), stem)
                    ordered = [sorted(ts) for ts in warps.values()]
                    first = [min(ts[i*32] for ts in ordered) for i in range(steps)]
                    last = [max(ts[(i+1)*32-1] for ts in ordered) for i in range(steps)]
                    # Partition by union: two adjacent steps may issue on staggered warps.
                    spans = {t for a,b in zip(first,last) for t in range(a,b+1)}
                    require(tcu <= spans, stem)
                    within, between = 0, 0
                    for i in range(1,steps):
                        gap = max(0,first[i]-last[i-1]-1)
                        if i % (k//16):
                            within += gap
                        else:
                            between += gap
                    phase = dict(to_first=first[0], step_spans=len(spans), within_tile_gaps=within,
                                 between_tile_gaps=between, after_last=cycles-last[-1]-1)
                    require(sum(phase.values()) == cycles, stem + ": partition")
                    require(flush_cycles <= phase["after_last"], stem + ": flush before last issue")
                    phases.append(dict(**common, core=core, **phase, flush_in_after_last=flush_cycles))
                    if core == 0 and seed == 1:
                        for begin in range(0,cycles,1000):
                            window = set(range(begin,min(cycles,begin+1000)))
                            bins.append(dict(K=k,mode=mode,begin=begin,width=len(window),
                                             dxa=len(dxa & window),tcu=len(tcu & window),
                                             both=len((dxa & window) & tcu)))
                require(ntransfers == counter["transfers"] and
                        sum(map(len,dsets)) == counter["worker_cycles"], stem + ": DXA accounting")
                device = metrics(set.union(*dsets), set.union(*tsets), set.union(*msets), cycles)
                summaries.append(dict(**common, scope="device_any", **device))
                same = (dsets[0]&tsets[0]) | (dsets[1]&tsets[1])
                summaries[-1]["both_same_core"] = len(same)
                summaries[-1]["both_cross_only"] = device["both"] - len(same)
    for row in summaries:
        for key in ("both_same_core", "both_cross_only"):
            row.setdefault(key, "")
    for table in (summaries, phases):
        first = [{k:v for k,v in r.items() if k != "seed"} for r in table if r["seed"] == 1]
        second = [{k:v for k,v in r.items() if k != "seed"} for r in table if r["seed"] == 2026]
        require(first == second, "Input seeds gave different timelines in aggregate")
    save(root/"overlap.csv", summaries)
    save(root/"phases.csv", phases)
    save(root/"timeline_bins.csv", bins)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results",type=Path)
    analyze(parser.parse_args().results)

