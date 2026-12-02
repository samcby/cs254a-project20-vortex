"""Plot the per-cycle observations in 1,000-cycle bins (core 0, first seed)."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable


def plot(root):
    with (root / "timeline_bins.csv").open() as f:
        rows = list(csv.DictReader(f))
    fig, axes = plt.subplots(2, 2, figsize=(10.2, 3.8), layout="constrained",
                             sharex="row", sharey=True)
    norm = Normalize(0, 100)
    for row, k in enumerate((64,256)):
        for col, mode in enumerate(("fused","intra")):
            ax = axes[row,col]
            data = [r for r in rows if int(r["K"]) == k and r["mode"] == mode]
            edges = [int(r["begin"])/1000 for r in data]
            edges.append(edges[-1] + int(data[-1]["width"])/1000)
            values = [[100*int(r[key])/int(r["width"]) for r in data]
                      for key in ("both","tcu","dxa")]
            ax.pcolormesh(edges,np.arange(4),values,cmap="viridis",norm=norm)
            ax.axvline(edges[-1],color="0.35",lw=0.8)
            ax.set_yticks([0.5,1.5,2.5],["Both","TCU issue","DXA busy"])
            ax.set_xlabel("Device cycles (thousands)")
            label = "Ordinary fusion" if mode == "fused" else "Intra-core pipeline"
            ax.set_title(f"{label}  ·  K = {k}",fontsize=11)
    fig.colorbar(ScalarMappable(norm=norm,cmap="viridis"),ax=axes,label="Cycles in bin (%)",
                 shrink=0.91)
    fig.savefig(root/"timeline.png",dpi=175)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results",type=Path)
    plot(parser.parse_args().results)

