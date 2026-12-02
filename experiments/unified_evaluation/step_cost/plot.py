"""Plot paired step timings within the original per-tile measurement boundary."""
import csv
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import numpy as np

root = Path(sys.argv[1])
with (root/"step_deltas.csv").open() as stream:
    rows = list(csv.DictReader(stream))
values = np.array([[int(r["step_cost_delta"]) for r in rows if int(r["tile"])==tile]
                   for tile in range(16)])
limit = max(abs(values.ravel()))
fig, axes = plt.subplots(2,1,figsize=(10.5,6.6),layout="constrained")
for core,ax in enumerate(axes):
    tiles = list(range(core,16,2))
    data = values[tiles]
    im = ax.imshow(data,aspect="auto",cmap="RdBu_r",norm=TwoSlopeNorm(0,-limit,limit))
    ax.set(xticks=range(16),yticks=range(8),
           yticklabels=[f"{t}  ({sum(values[t]):+,})" for t in tiles],
           ylabel="Tile (net cycles)",xlabel="K step (16 K elements each)")
    ax.set_title(f"Core {core}",loc="left",fontsize=11)
    for (y,x),v in np.ndenumerate(data):
        ax.text(x,y,str(v),ha="center",va="center",fontsize=7,
                color="white" if abs(v)>0.58*limit else "black")
fig.colorbar(im,ax=axes,label="Two slots minus one slot (cycles)",shrink=.76)
fig.suptitle("K = 256   |   Change in TCU step span and preceding intra-tile gap")
fig.savefig(root/"step_deltas.png",dpi=165)

