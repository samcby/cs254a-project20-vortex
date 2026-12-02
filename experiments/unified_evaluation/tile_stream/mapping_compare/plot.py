"""Show the measured duration of a local output handoff and the GEMM group's wait."""
import csv
import sys
from pathlib import Path

import matplotlib.pyplot as plt

out = Path(sys.argv[1])
with (out / "slot_waits.csv").open() as stream:
    selected = [r for r in csv.DictReader(stream) if r["tiles"] == "128" and r["seed"] == "1"
                and r["core"] == "0" and 32 <= int(r["ordinal"]) <= 34]

fig, axes = plt.subplots(2, 1, figsize=(8, 4.6), sharex=True, layout="constrained")
for ax, mode, name in zip(axes, ("intra1", "intra2"), ("1 postprocessing warp", "2 postprocessing warps")):
    rows = [r for r in selected if r["mode"] == mode]
    assert [int(r["tile"]) for r in rows] == [64, 66, 68]
    base = int(rows[0]["producer_publish"])
    for r in rows:
        publish = max(int(r["producer_publish"]), int(r["consumer_want_ready"]))
        release = int(r["consumer_release"])
        waiting = int(r["producer_wait_free"])
        ax.barh(1, (release-publish)/1000, left=(publish-base)/1000, height=0.36, color="#3483a5")
        if waiting:
            ax.barh(0, waiting/1000, left=(release-base-waiting)/1000, height=0.36, color="#ad6028")
        ax.text(((publish+release)/2-base)/1000, 1, r["tile"], va="center", ha="center", color="white", fontsize=9)
    ax.set(yticks=[0,1], yticklabels=["GEMM waiting for slot","Consumer processing tile"], title=name)
    ax.spines[["top","right"]].set_visible(False)
axes[-1].set_xlabel("Thousands of cycles since core 0 published output tile 64")
fig.savefig(out / "handoff_128.png", dpi=170)

