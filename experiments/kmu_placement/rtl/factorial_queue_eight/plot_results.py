"""Plot whole-launch cost, completion cadence and the producer's six slot waits."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
COLORS = {"ss": "#606873", "sp": "#985c1e", "ps": "#3175a0", "pp": "#22725d"}


def rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def main(out):
    totals = rows(out/"length_comparison.csv")
    pairs = rows(out/"pair_intervals.csv")
    tiles = rows(out/"per_tile.csv")
    fig, axes = plt.subplots(1, 3, figsize=(12.4, 4.2), gridspec_kw={"width_ratios": [0.85, 1.1, 1.1]})
    for p, color in COLORS.items():
        t = [r for r in totals if r["policy"] == p]
        axes[0].plot([int(r["tiles"]) for r in t], [float(r["device_cycles_per_tile"])/1000 for r in t],
                     color=color, marker="o", label=p.upper())
        groups = [r for r in pairs if r["policy"] == p and r["tiles"] == "8" and r["window"] != "drain"]
        axes[1].plot(range(4), [int(r["cycles"])/2000 for r in groups], color=color, marker="o")
        waits = [r for r in tiles if r["policy"] == p and r["tiles"] == "8" and r["tile"] not in ("0", "1", "drain")]
        axes[2].plot([int(r["tile"]) for r in waits], [int(r["producer_wait_for_tile"])/1000 for r in waits],
                     color=color, marker="o")
    for ax in axes:
        ax.grid(axis="y", color="#dedede", linewidth=0.6)
        ax.set_axisbelow(True)
        ax.spines[["right", "top"]].set_visible(False)
        ax.set_ylim(bottom=0)
    axes[0].set(title="Whole launch", xlabel="Output tiles", ylabel="Thousand cycles / tile", xticks=[4,8], xlim=(3.5,8.5))
    axes[1].set(title="Time between completed pairs", xlabel="Tile pair in the 8-tile launch", ylabel="Thousand cycles / tile")
    axes[1].set_xticks(range(4), ["0–1","2–3","4–5","6–7"])
    axes[2].set(title="Producer wait before overwriting", xlabel="Tile entering a reused slot (8-tile launch)",
                ylabel="Thousand cycles", xticks=range(2,8))
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=4, frameon=False,
               title="Producer publication / consumer acknowledgement   (S = single tile, P = pair)")
    fig.subplots_adjust(top=0.74, bottom=0.16, wspace=0.38, left=0.065, right=0.99)
    fig.savefig(out/"stream_length.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", nargs="?", type=Path, default=HERE/"results")
    main(parser.parse_args().out)
