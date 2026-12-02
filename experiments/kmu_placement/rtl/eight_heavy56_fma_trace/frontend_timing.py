"""Account for the fetch and decode interval between two FMA schedules, including loop control."""
import argparse
from collections import Counter, defaultdict
import csv
import gzip
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from batched_publish.slot_reuse import fields
from eight_heavy56_fma_trace.analyze import case_row, retirements
from eight_heavy56_ilp.analyze import CASES
from eight_heavy56_ilp.loop_activity import instructions
from gemm_trace.core_overlap import write_rows


def measure(out, previous, insns, case):
    mode, warps, elements = case
    _, retired = retirements(previous, insns, mode, warps, elements)
    body = case_row(previous, "loop_activity.csv", mode)
    first, branch = (int(body[key], 16) for key in ("inner_loop_pc", "back_branch_pc"))
    program = list(range(first, branch+1, 4))
    assert [insns[pc][1] for pc in program].count("fmadd.s") == elements
    points = ("schedule", "fetchq", "ic_req", "decode", "unlock")
    stream = defaultdict(list)
    with gzip.open(out/f"fma_{mode}.log.gz", "rt") as raw:
        for line in raw:
            if not any(line.startswith("FMA stage="+s+" ") for s in (*points, "front_control")):
                continue
            e = fields(line)
            pc = int(e["pc"], 16)
            assert pc in program and e["wid"] == e["slot"]
            stage = e.get("point", e["stage"])
            stream[int(e["wid"]),stage].append((pc, int(e["cycle"])))

    totals = defaultdict(Counter)
    for wid, commits in retired.items():
        scheduled = stream[wid,"schedule"]
        rows = [dict(pc=pc, schedule=tick) for pc,tick in scheduled]
        pcs = [r["pc"] for r in rows]
        size = len(program)*56
        assert len(pcs) % size == 0 and pcs == program*(len(pcs)//len(program))
        for point in points[1:]:
            expected = rows if point != "unlock" else [r for r in rows if r["pc"] != branch]
            events = stream[wid,point]
            assert len(expected) == len(events), (mode, wid, point, len(expected), len(events))
            for row,(pc,tick) in zip(expected, events):
                assert row["pc"] == pc
                row[point] = tick
        fmas = [r for r in rows if insns[r["pc"]][1] == "fmadd.s"]
        assert len(fmas) == len(commits)
        for r,(pc,t) in zip(fmas, commits):
            assert r["pc"] == pc
            r["retire"] = t
        for pos in range(0,len(rows),size):
            batch = rows[pos:pos+size]
            indices = [i for i,r in enumerate(batch) if "retire" in r]
            assert len(indices) == 56*elements
            for i,j in zip(indices, indices[1:]):
                # The next fetched instruction may be a counter update or a branch.
                parts = Counter()
                for k in range(i,j):
                    cur, nxt = batch[k:k+2]
                    parts["schedule_to_fetch_queue"] += cur["fetchq"]-cur["schedule"]
                    parts["fetch_queue_to_icache_port"] += cur["ic_req"]-cur["fetchq"]
                    parts["icache_port_to_decode"] += cur["decode"]-cur["ic_req"]
                    if cur["pc"] == branch:
                        parts["branch_decode_to_next_schedule"] += nxt["schedule"]-cur["decode"]
                    else:
                        parts["decode_to_unlock"] += cur["unlock"]-cur["decode"]
                        parts["unlock_to_next_schedule"] += nxt["schedule"]-cur["unlock"]
                assert min(parts.values()) >= 0
                assert sum(parts.values()) == batch[j]["schedule"]-batch[i]["schedule"]
                for group in ("all", "direct_fma" if j==i+1 else "includes_loop_control"):
                    count = totals[group]
                    count.update(parts)
                    count["pairs"] += 1
                    count["decoded_by_previous_retire"] += batch[j]["decode"] <= batch[i]["retire"]
                    count["schedule_gap"] += batch[j]["schedule"]-batch[i]["schedule"]
    result = []
    components = ("schedule_gap","schedule_to_fetch_queue","fetch_queue_to_icache_port","icache_port_to_decode",
                  "decode_to_unlock","unlock_to_next_schedule","branch_decode_to_next_schedule")
    for group,c in totals.items():
        n = c["pairs"]
        result.append(dict(mapping=mode, adjacent_pair=group, pairs=n, decoded_by_previous_retire=c["decoded_by_previous_retire"],
                           **{k: round(c[k]/n,6) for k in components}))
    return result


def plot(out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D

    with (out/"timeline_sample.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.3), sharex=True, sharey=True)
    segments = (("head","eligible","#bfc5ce","Head awaiting eligibility"),
                ("eligible","issue","#c78753","Eligible until grant"),
                ("issue","fpu_accept","#527b9a","Issue to FPU accept"),
                ("fpu_accept","retire","#348274","FPU accept to retirement"))
    for ax, mode, title in zip(axes, ("w2e4","w2e8"), ("4 elements per lane", "8 elements per lane")):
        sample = [r for r in rows if r["mapping"] == mode]
        assert len(sample) == 4
        origin = int(sample[0]["issue"])
        for j,r in enumerate(sample):
            for a,b,color,_ in segments:
                left, right = int(r[a])-origin, int(r[b])-origin
                ax.barh(j, right-left, left=left, height=.38, color=color, zorder=2)
            ax.scatter(int(r["retire"])-origin, j, s=19, color="#143c38", zorder=3)
        ax.grid(axis="x", linewidth=.5, alpha=.25)
        ax.set_title(title)
        ax.spines[["top","right","left"]].set_visible(False)
        ax.set_yticks(range(4), labels=[f"FMA {i}" for i in range(1,5)])
        ax.set_xlabel("Cycles from the first shown issue")
    axes[0].invert_yaxis()
    axes[0].set_ylabel("Consecutive FMA instructions, warp 0")
    handles = [Patch(facecolor=color,label=label) for *_,color,label in segments]
    handles.append(Line2D([],[],linestyle="",marker="o",color="#143c38",label="Retired"))
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=8.7)
    fig.subplots_adjust(left=.11, right=.99, bottom=.29, top=.89, wspace=.16)
    fig.savefig(out/"same_warp_timeline.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", nargs="?", type=Path, default=HERE/"results")
    p.add_argument("--previous", type=Path, default=HERE.parent/"eight_heavy56_ilp/results")
    p.add_argument("--plot", action="store_true")
    args = p.parse_args()
    insns = instructions(args.previous)
    rows = [row for case in CASES for row in measure(args.out, args.previous, insns, case)]
    write_rows(args.out/"frontend_intervals.csv", rows)
    if args.plot:
        plot(args.out)
