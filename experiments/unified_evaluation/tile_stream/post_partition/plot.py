"""Plot the hotspot pilot and the selected split across independent launches."""
import csv
from pathlib import Path
import sys

import matplotlib.pyplot as plt

out = Path(sys.argv[1])
def read(name):
    with (out / name).open() as stream:
        return list(csv.DictReader(stream))

pilot = read("pilot.csv")
dense = read("dense.csv")
def percent(row):
    return 100 * int(row["vs_paired_cycles"]) / int(row["paired_fused"])

fig, (a, b) = plt.subplots(1, 2, figsize=(9, 3.5), layout="constrained")
a.bar(["Original", "ReLU", "+4", "+8", "+16"], [percent(r) for r in pilot], color="#397386")
a.set(ylabel="Cycles vs. paired fusion (%)", xlabel="Work moved to GEMM core",
      title="128-tile pilot")
b.plot([int(r["tiles"]) for r in dense], [percent(r) for r in dense], "o-", ms=3, color="#397386")
b.set(xlabel="Output tiles", xticks=range(64,129,16), title="Selected split, independent launches",
      ylabel="Cycles vs. paired fusion (%)")
for ax in (a, b):
    ax.axhline(0, color="0.3", lw=0.8)
    ax.spines[["top","right"]].set_visible(False)
fig.savefig(out / "partition.png", dpi=165)

