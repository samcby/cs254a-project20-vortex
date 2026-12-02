"""Plot measured RTL wall time and the marginal effect of paired acknowledgments."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, MaxNLocator


def plot(out):
    with (out / "summary.csv").open(newline="") as f:
        results = {r["policy"]: r for r in csv.DictReader(f)}
    order = ("ss", "sp", "ps", "pp")
    duration = {p: int(results[p]["device_cycles"]) for p in order}
    scans = [int(results[p]["any_l2_scan_cycles"]) for p in order]
    other = [duration[p]-scan for p, scan in zip(order, scans)]
    fig, (total, effect) = plt.subplots(1, 2, figsize=(10.3, 3.4), width_ratios=[1.5, 1], layout="constrained")
    labels = ("Single / single", "Single / paired", "Paired / single", "Paired / paired")
    total.barh(labels, scans, color="#3b6f97", label="L2 scanning")
    total.barh(labels, other, left=scans, color="#c7d5de", label="No bank scanning")
    for y, p in enumerate(order):
        total.annotate(f"{duration[p]:,}", (duration[p], y), xytext=(4,0), textcoords="offset points", va="center", fontsize=8)
    total.set_xlim(0, max(duration.values())*1.23)
    total.invert_yaxis()
    total.set_xlabel("Device cycles")
    total.set_title("Publish / acknowledge policy", loc="left")
    total.legend(loc="upper left", bbox_to_anchor=(0, -0.23), frameon=False, ncols=2, fontsize=8)
    savings = [duration["ss"]-duration["sp"], duration["ps"]-duration["pp"]]
    names = ["Single publish", "Paired publish"]
    extent = max(1, max(abs(s) for s in savings))
    effect.barh(names, savings, color=["#377b6d" if s >= 0 else "#9f5838" for s in savings], height=.47)
    effect.axvline(0, color="#465662", lw=.8)
    effect.set_xlim(min(0,min(savings))-.24*extent, max(0,max(savings))+.30*extent)
    for y, val in enumerate(savings):
        pos = val >= 0
        effect.annotate(f"{val:+,}", (val, y), xytext=(4 if pos else -4, 0), textcoords="offset points",
                        ha="left" if pos else "right", va="center", fontsize=9)
    effect.set_ylim(1.6, -.6)
    effect.set_title("Cycles saved by pairing acks", loc="left")
    effect.set_xlabel("Positive values mean fewer cycles")
    for ax in (total,effect):
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v,_: f"{v/1000:g}k" if v else "0"))
        ax.tick_params(length=0, labelsize=9)
        ax.grid(axis="x", color="#d7dfe4", lw=.6)
        ax.set_axisbelow(True)
        ax.spines[["top","right","left"]].set_visible(False)
    fig.savefig(out / "queue_factorial.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    plot(p.parse_args().out)
