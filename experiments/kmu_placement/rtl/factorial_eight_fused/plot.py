"""Plot measured launch cost and the last output store for each of the eight tiles."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent


def read(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def main(out):
    summary = read(out/"comparison.csv")
    tiles = read(out/"output_tiles.csv")
    fig, (cost, progress) = plt.subplots(1, 2, figsize=(8.6, 3.6), layout="constrained")
    labels = ("Ordinary fusion", "Cross-core PP")
    for idx, row in enumerate(summary):
        other, scan = (int(row[k])/1000 for k in ("cycles_without_l2_scan", "any_l2_scan_cycles"))
        cost.bar(idx, other, width=0.51, color="#638798", label="Outside L2 scan" if idx == 0 else None)
        cost.bar(idx, scan, bottom=other, width=0.51, color="#b77934", label="L2 scanning" if idx == 0 else None)
        cost.text(idx, other+scan+4, f"{int(row['device_cycles']):,}", ha="center", fontsize=9)
    cost.set_xticks([0, 1], labels)
    cost.set(title="Launch to idle", ylabel="Thousand device cycles", ylim=(0, 296))
    cost.legend(loc="upper left", frameon=False, fontsize=8)
    for mode, label, color, marker in (("fused", labels[0], "#24765f", "o"),
                                       ("cross_core_pp", labels[1], "#99551d", "s")):
        series = [r for r in tiles if r["mapping"] == mode]
        progress.plot([int(r["tile"]) for r in series], [int(r["last_store"])/1000 for r in series],
                      color=color, marker=marker, label=label, linewidth=1.4, markersize=4)
    progress.set(title="Last output store issued per tile", xlabel="Output tile", xticks=range(8),
                 ylabel="Thousand cycles from launch", ylim=(0, 296))
    progress.legend(loc="upper left", frameon=False, fontsize=8)
    for ax in (cost, progress):
        ax.set_axisbelow(True)
        ax.grid(axis="y", linewidth=0.6, color="#ddd")
        ax.spines[["right", "top"]].set_visible(False)
    fig.savefig(out/"eight_tile_comparison.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", nargs="?", type=Path, default=HERE/"results")
    main(parser.parse_args().out)
