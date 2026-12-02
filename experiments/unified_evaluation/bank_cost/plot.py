"""Show which bank physically overlaps a denied TCU row read in each step tick."""
from pathlib import Path
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
import numpy as np
from analyze import Trace

root=Path(sys.argv[1])
fig,axes=plt.subplots(3,1,figsize=(10,6.4),sharex=True,layout="constrained")
palette=["#ffffff","#a6c7de","#297b54","#f5d9bb","#bc5527","#353080"]
cases=[(1,"baseline",0,"One slot, original arbiter"),(2,"baseline",0,"Two slots, original arbiter"),
       (2,"focus",2,"Two slots, concurrent TCU read enabled at step entry")]
for ax,(slots,scope,mode,title) in zip(axes,cases):
    tr=Trace(root/f"s{slots}_{scope}_m{mode}.events.gz")
    a,b,silent=tr.step(10,7)
    cells=np.zeros((32,b-a+1),dtype=int)
    for t in range(a,b+1):
        dx,grant=tr.dx.get(t,0),tr.tc.get(t,0)
        head=tr.contenders.get(t,grant)
        for bank in range(32):
            d=(dx>>bank)&1
            g=(grant>>bank)&1
            h=(head>>bank)&1
            cells[bank,t-a]=(5 if d and g else 2 if g else 4 if d and h else
                              3 if h else 1 if d else 0)
    ax.imshow(cells,aspect="auto",origin="lower",interpolation="nearest",extent=[0,b-a+1,-.5,31.5],
              cmap=ListedColormap(palette),vmin=-.5,vmax=5.5)
    ax.axvline(b-a+1,color="0.3",lw=.8)
    ax.set(title=f"{title}  ({b-a+1} cycles)",ylabel="Bank",yticks=[0,8,16,24,31])
axes[-1].set(xlabel="Cycles since first useful TCU issue",xlim=(0,722))
labels=["DXA granted","TCU granted","TCU row held","Held + DXA on this bank","Both granted"]
fig.legend([Patch(color=c) for c in palette[1:]],labels,ncol=3,loc="outside lower center",frameon=False)
fig.suptitle("Core 0, tile 10, K step 7  |  Local-memory arbitration")
fig.savefig(root/"focus_banks.png",dpi=170)

