"""Plot the three end-to-end crossover curves."""
import csv
import sys
from pathlib import Path

import matplotlib.pyplot as plt

out = Path(sys.argv[1])
with (out / "measurements.csv").open() as stream:
    rows = list(csv.DictReader(stream))
fig, ax = plt.subplots(figsize=(7.4, 3.8), layout="constrained")
ax.axhline(0, color="0.4", lw=1)
for rounds, color, marker in [(48, "#347ca0", "s"), (56, "#197151", "o"), (64, "#ae6128", "^")]:
    series = [r for r in rows if int(r["fma"]) == rounds]
    ax.plot([int(r["tiles"]) for r in series], [float(r["delta_pct"]) for r in series],
            color=color, marker=marker, ms=4, label=f"{rounds} FMA/element")
ax.set(xlabel="Output tiles per independent launch", xticks=range(64, 129, 8),
       ylabel="Cross-core cycle change vs. fusion (%)",
       title="End-to-end sensitivity to postprocessing work")
ax.legend(frameon=False, ncols=3, fontsize=9)
ax.spines[["top", "right"]].set_visible(False)
fig.savefig(out / "crossover.png", dpi=175)
