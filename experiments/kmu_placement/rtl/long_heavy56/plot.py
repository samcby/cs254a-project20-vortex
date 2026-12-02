"""Plot measured long-stream RTL cost and the original SimX crossover replay."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

HERE = Path(__file__).resolve().parent


def records(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def plot(paired, original):
    rows = records(paired/"summary.csv")
    old = records(original/"comparison.csv")
    fig, (latency, ratio) = plt.subplots(1, 2, figsize=(10.8, 4.25), layout="constrained")
    for mode, label, color, marker in (("fused", "Ordinary fusion", "#333333", "o"),
                                        ("w4", "Paired queue, 4 post warps", "#177777", "s"),
                                        ("w8", "Paired queue, 8 post warps", "#ac5927", "^")):
        points = sorted((int(r["tiles"]), float(r["cycles_per_tile"])) for r in rows if r["mapping"] == mode)
        x, y = zip(*points)
        latency.plot(x, y, marker=marker, label=label, color=color)
    latency.set(title="Cost of each output tile on RTL", ylabel="Launch-to-idle cycles / tile")
    latency.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value/1000:g}k"))
    latency.set_ylim(bottom=0)
    for backend, label, color, marker in (("simx", "Timing SimX", "#485c94", "o"),
                                          ("rtl", "Dual-core RTL", "#ac5927", "^")):
        points = sorted((int(r["tiles"]), int(r[f"{backend}_split"])/int(r[f"{backend}_fused"])) for r in old)
        x, y = zip(*points)
        ratio.plot(x, y, marker=marker, label=label, color=color)
        if backend == "simx" and 96 in x:
            value = y[x.index(96)]
            ratio.annotate(f"{value:.3f}× at 96", xy=(96, value),
                           xytext=(6, 12), textcoords="offset points",
                           color=color, fontsize=9)
    ratio.axhline(1, linestyle=":", color="0.4", label="Equal latency")
    ratio.set(title="Original per-tile queue program", ylabel="Split latency / ordinary fusion latency")
    for ax in (latency, ratio):
        ax.set_xlabel("Output tiles per independent launch")
        ax.set_xticks(sorted({int(r["tiles"]) for r in (rows if ax is latency else old)}))
        ax.grid(axis="y", color="0.88", linewidth=0.7)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False, fontsize=9)
    fig.savefig(paired/"long_stream.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paired", type=Path, default=HERE/"results")
    parser.add_argument("--original", type=Path, default=HERE/"legacy/results")
    args = parser.parse_args()
    plot(args.paired, args.original)
