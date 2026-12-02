"""Compare the matched light and heavy eight-tile RTL runs using their own fused baselines."""
import argparse
import csv
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from gemm_trace.core_overlap import write_rows


def comparison(folder, name, k, rounds, consumers):
    with (folder/"comparison.csv").open(newline="") as f:
        cases = {r["mapping"]: r for r in csv.DictReader(f)}
    f, p = cases["fused"], cases["pp"]
    fused, paired = int(f["device_cycles"]), int(p["device_cycles"])
    scan = int(p["any_l2_scan_cycles"])-int(f["any_l2_scan_cycles"])
    other = int(p["cycles_without_l2_scan"])-int(f["cycles_without_l2_scan"])
    assert int(f["tiles"]) == int(p["tiles"]) == 8 and paired-fused == scan+other
    return dict(workload=name, k=k, fma_per_element=rounds, pp_consumer_warps=consumers,
                fused_cycles=fused, pp_cycles=paired, pp_over_fused=paired/fused,
                pp_minus_fused=paired-fused, scan_difference=scan, non_scan_difference=other)


def pair_windows(folder, name, costs):
    # Odd and even tiles can finish out of order under ordinary fusion. The
    # pair's output has been issued only when both tiles have issued their last store.
    filename, key = ("output_tiles.csv","last_store") if name == "light" else ("tile_progress.csv","last_output_store")
    with (folder/filename).open(newline="") as f:
        data = list(csv.DictReader(f))
    rows = []
    for mode in ("fused","pp"):
        label = "cross_core_pp" if mode == "pp" and name == "light" else mode
        ends = {int(t["tile"]):int(t[key]) for t in data if t["mapping"] == label}
        assert set(ends) == set(range(8))
        prev = 0
        for t in range(0,8,2):
            end = max(ends[t],ends[t+1])
            assert min(ends[t], ends[t+1]) > prev
            rows.append(dict(workload=name, mapping=mode, phase=f"tiles_{t}_{t+1}",
                             begin=prev, end=end, elapsed=end-prev))
            prev = end
        idle = costs[f"{mode}_cycles"]
        assert prev <= idle
        rows.append(dict(workload=name, mapping=mode, phase="last_store_to_idle",
                         begin=prev, end=idle, elapsed=idle-prev))
    return rows


def plot(out, costs, progress):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (delta, tiles) = plt.subplots(1,2, figsize=(9.2,3.7), layout="constrained")
    for i, row in enumerate(costs):
        other, scan = row["non_scan_difference"]/1000, row["scan_difference"]/1000
        delta.bar(i, other, width=0.56, color="#658493", label="Outside L2 scan" if i==0 else None)
        delta.bar(i, scan, bottom=other, width=0.56, color="#bc7a34", label="L2 scanning" if i==0 else None)
        delta.text(i, (other+scan)*1.012, f"{row['pp_minus_fused']:,}", ha="center", fontsize=9)
    delta.set_xticks([0,1], ["K=16, ReLU", "K=256, ReLU\n+ 56 FMA"])
    delta.set(title="Extra cycles for the cross-core mapping", ylabel="Thousand cycles (PP minus fusion)")
    delta.margins(y=0.17)
    delta.legend(loc="upper left", frameon=False, fontsize=8)
    for mode, label, color in (("fused","Ordinary fusion","#287462"),("pp","Cross-core PP","#a46125")):
        data = [r for r in progress if r["mapping"] == mode]
        assert sorted(int(r["tile"]) for r in data) == list(range(8))
        tiles.plot([int(r["tile"]) for r in data], [int(r["last_output_store"])/1000 for r in data],
                   label=label, marker="o", markersize=4, linewidth=1.4, color=color)
    tiles.set(title="K=256, last output store issued per tile", xlabel="Output tile", xticks=range(8),
              ylabel="Thousand cycles from launch", ylim=(0,None))
    tiles.legend(frameon=False, fontsize=8)
    for ax in (delta,tiles):
        ax.set_axisbelow(True)
        ax.grid(axis="y", linewidth=0.6, color="#ddd")
        ax.spines[["top","right"]].set_visible(False)
    fig.savefig(out/"heavy_comparison.png", dpi=160)
    plt.close(fig)


def main(out, light, draw):
    costs = [comparison(light, "light", 16, 0, 1), comparison(out, "heavy", 256, 56, 8)]
    write_rows(out/"workload_comparison.csv", costs)
    write_rows(out/"pair_progress.csv", pair_windows(light, "light", costs[0])+pair_windows(out, "heavy", costs[1]))
    if draw:
        with (out/"tile_progress.csv").open(newline="") as f:
            plot(out, costs, list(csv.DictReader(f)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", nargs="?", type=Path, default=HERE/"results")
    p.add_argument("--light", type=Path, default=HERE.parent/"factorial_eight_fused/results")
    p.add_argument("--plot", action="store_true")
    args = p.parse_args()
    main(args.out, args.light, args.plot)
