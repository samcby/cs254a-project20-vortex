"""Plot speedup relative to the ordinary fusion in the same device binary."""
import csv
from pathlib import Path
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

root=Path(sys.argv[1])
with (root/"comparisons.csv").open() as f:
    data=[r for r in csv.DictReader(f) if r["seed"]=="1"]
fig,axes=plt.subplots(1,2,figsize=(10.2,4),layout="constrained",sharey=True)
for ax,k in zip(axes,(64,256)):
    ax.axhline(1,color="black",ls="--",lw=1,label="Ordinary fusion")
    for mode,n,col in (("split",1,"#7d8289"),("split4",4,"#21788c"),("split8",8,"#b45d19")):
        rows=[r for r in data if r["mode"]==mode and int(r["K"])==k and
              (mode=="split" or r["series"]!="base")]
        rows.sort(key=lambda r:int(r["rounds"]))
        ax.plot([int(r["rounds"]) for r in rows],[float(r["speedup"]) for r in rows],
                color=col,marker=".",lw=1.5,label=f"{n} post-processing warps")
    ax.set_title(f"K = {k}")
    ax.set(xlabel="Extra FP32 FMAs per output element",ylim=(0,1.06))
    ax.grid(alpha=.20)
axes[0].set_ylabel("Speedup over ordinary fusion (×)")
handles,labels=axes[0].get_legend_handles_labels()
fig.legend(handles,labels,loc="outside lower center",ncol=2,frameon=False)
fig.savefig(root/"stage_balance.png",dpi=170)

