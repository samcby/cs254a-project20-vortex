"""Plot both split runs with identical event definitions and separate, labeled time scales."""
import argparse
import csv
from itertools import groupby
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator


def read(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def spans_from_ticks(ticks):
    for _, run in groupby(enumerate(sorted(set(ticks))), lambda pair: pair[1]-pair[0]):
        points = [t for _, t in run]
        yield points[0], points[-1]+1


def plot(out):
    fig, axes = plt.subplots(2, 1, figsize=(10, 5.7), layout="constrained")
    blue, orange, purple, slate = "#165d93", "#bf611b", "#654994", "#405662"
    for ax, backend in zip(axes, ("RTL", "SimX")):
        rtl = backend == "RTL"
        header = next(r for r in read(out / ("rtl_fence_windows.csv" if rtl else "simx_summary.csv"))
                      if r["mode"] == "split")
        lo = int(header["begin" if rtl else "kmustart"])
        hi = int(header["end" if rtl else "done"])
        def band(y, intervals, color, h=.46, short=False):
            for begin, end in intervals:
                left, right = max(lo, begin), min(hi, end)
                if left >= right:
                    continue
                ax.broken_barh([((left-lo)/1000, (right-left)/1000)], (y-h/2, h),
                               facecolors=color, linewidths=0)
                if short and right-left == 1:
                    ax.vlines((left-lo)/1000, y-.12, y+.12, color=color, linewidth=.6)
        if rtl:
            events = read(out / "rtl_tcu_activity.csv")
            issue = [[int(r["cycle"]) for r in events if r["mapping"]=="split" and int(r["tile"])==i
                      and int(r["accepts"])] for i in range(4)]
            fences = [[], []]
            scan = set()
            changes = {}
            for line in (out / "rtl_fence_split.log").read_text().splitlines():
                token = line.split()
                if token[:1] in (["FENCE"], ["SCAN"]):
                    t, unit, state = map(int, token[1:])
                    key = token[0], unit
                    if key in changes:
                        a, previous = changes[key]
                        if key[0] == "FENCE" and previous:
                            fences[unit].append((a, t))
                        if key[0] == "SCAN" and previous == 3:
                            scan.update(range(max(a, lo), min(t, hi)))
                    changes[key] = t, state
            handoff = read(out / "rtl_tile_handoffs.csv")
        else:
            issues = [[] for _ in range(4)]
            scan = set()
            for line in (out / "simx_split_observed.events").read_text().splitlines():
                if line.startswith("G TCU "):
                    _, _, t, _core, warp, *_ = line.split()
                    issues[int(warp)].append(int(t))
                elif line.startswith("Q SCAN "):
                    scan.add(int(line.split()[2]))
            issue = [[c for w in issues for c in w[32*i:32*(i+1)]] for i in range(4)]
            holds = read(out / "simx_fences.csv")
            fences = [[(int(r["start"]),int(r["end"])) for r in holds if int(r["core"])==core] for core in (0, 1)]
            handoff = read(out / "simx_handoff.csv")
        for i, ticks in enumerate(issue):
            band(4, spans_from_ticks(ticks), blue)
            x = (min(ticks)-lo)/1000
            ax.plot(x, 4, "D", ms=3, color=blue)
            ax.annotate(str(i), (x, 4), xytext=(0, 5), textcoords="offset points", ha="center", fontsize=8)
        band(3, fences[0], orange, short=True)
        for r in handoff:
            left, right = int(r["ready_poll_l2"]), int(r["ack_l2"])
            band(2, [(left, right)], ("#cbdce6", "#e1eaf0")[int(r["tile"]) % 2], .68)
            ax.text(((left+right)/2-lo)/1000, 2, "tile " + r["tile"], ha="center", va="center", fontsize=8)
        band(1, fences[1], orange, short=True)
        band(0, spans_from_ticks(scan), purple)
        ax.set(xlim=(0, (hi-lo)/1000), ylim=(-.6, 4.75),
               yticks=range(5), yticklabels=("L2 scanning", "Consumer fence", "Consumer handoff",
                                            "Producer fence", "GEMM issue"))
        ax.set_title(f"{backend}   {hi-lo:,} device cycles", loc="left", color=slate, fontsize=11, fontweight="bold")
        ax.set_xlabel("Thousands of cycles from device launch", fontsize=9)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=8))
        ax.grid(axis="x", linewidth=.4, alpha=.3)
        ax.set_axisbelow(True)
        ax.tick_params(length=0, labelsize=9)
        ax.spines[["left","top","right"]].set_visible(False)
    fig.savefig(out / "split_timeline.png", dpi=180)
    plt.close(fig)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    plot(parser.parse_args().out)
