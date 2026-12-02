"""Tile handoff timeline for core 0, reconstructed from the read-only observer."""
import csv
from pathlib import Path
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

root = Path(sys.argv[1])
with (root/"tiles.csv").open() as f:
    rows = [r for r in csv.DictReader(f) if r["core"]=="0" and r["seed"]=="1"]
fig, axes = plt.subplots(2,1,figsize=(9,6.4),layout="constrained")
for ax,k in zip(axes,("64","256")):
    for r in (row for row in rows if row["K"]==k):
        def t(key):
            return int(r[key])/1000
        y = int(r["ordinal"])
        ax.hlines(y,t("relu_begin"),t("relu_last_store_send"),color="#3578a8",linewidth=3)
        for key,marker,color in (("gemm_publish","|","#111111"),("relu_begin",">","#3578a8"),
                                 ("relu_last_store_send","<","#3578a8"),("consumer_release","|","#d57a21")):
            ax.plot(t(key),y,marker=marker,color=color,markersize=7)
        if int(r["wait_all"]):
            ax.hlines(y+0.24,t("all_producers_request_slot"),t("consumer_release"),
                      color="#a83439",linewidth=2.5,linestyle="--" if y==7 else "-")
    ax.set(title=f"K = {k}",yticks=list(range(8)),yticklabels=list(range(0,16,2)),ylabel="Output tile")
    ax.invert_yaxis()
    ax.grid(axis="x",alpha=.2)
axes[-1].set_xlabel("Device cycles (thousands)")
fig.legend(handles=[Line2D([],[],color="k",marker="|",lw=0,label="GEMM publish"),
                    Line2D([],[],color="#3578a8",lw=3,label="First C load to final Y store request"),
                    Line2D([],[],color="#d57a21",marker="|",lw=0,label="Consumer release"),
                    Line2D([],[],color="#a83439",lw=2,label="All producers waiting (dashed = final drain)")],
           loc="outside lower center",ncol=2,frameon=False)
fig.savefig(root/"tile_handoff.png",dpi=155)

