"""Draw the measured gap at equal output counts for the 128-tile launch."""
import csv
from pathlib import Path
import sys

import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

out = Path(sys.argv[1])
with (out / "tile_completions.csv").open() as source:
    times = {(r["mode"], int(r["rank"])): int(r["cycle"]) for r in csv.DictReader(source)
             if r["tiles"] == "128" and r["seed"] == "1"}
ranks = list(range(2, 129, 2))
gaps = [times["split8", i] - times["fused", i] for i in ranks]
fig, ax = plt.subplots(figsize=(7.5, 3.7), layout="constrained")
ax.axhline(0, color="0.5", linewidth=1)
ax.plot(ranks, gaps, color="#265b82", linewidth=2)
ax.scatter([84], [gaps[ranks.index(84)]], color="#265b82")
ax.annotate("84 outputs", xy=(84, gaps[ranks.index(84)]), xytext=(6, 13), textcoords="offset points")
ax.set(xlabel="Completed output tiles (pairs)", ylabel="Split minus fused (cycles)",
       title="Time to produce the same number of outputs in the 128-tile run",
       xticks=[2, 16, 32, 48, 64, 80, 96, 112, 128])
ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:,.0f}"))
ax.spines[["top", "right"]].set_visible(False)
fig.savefig(out / "completion_gap.png", dpi=170)

