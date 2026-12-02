"""Plot the independent launch gaps alongside the 128-tile output trace."""
import csv
import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

out = Path(sys.argv[1])
with (out / "comparison.csv").open() as stream:
    rows = list(csv.DictReader(stream))
sizes = [int(r["tiles"]) for r in rows]
fig, ax = plt.subplots(figsize=(8.2, 4.2), layout="constrained")
ax.axhline(0, linewidth=1, color="0.25")
ax.plot(sizes, [int(r["split_minus_fused"]) for r in rows], "o-", color="#1b5281",
        label="Independent launch, including drain", markersize=4)
ax.plot(sizes, [int(r["long_run_prefix_delta"]) for r in rows], "--", color="#a36537",
        label="Output milestone inside the 128-tile launch")
ax.set(xticks=sizes[::2], xlabel="Output tiles", ylabel="Cross-core minus ordinary fusion (cycles)",
       title="Break-even across independent two-core launches")
ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
ax.legend(frameon=False)
ax.spines[["top", "right"]].set_visible(False)
fig.savefig(out / "break_even.png", dpi=170)
