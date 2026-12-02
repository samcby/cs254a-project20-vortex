"""Reconstruct the consumer windows and queue-slot reuse for each interleaving configuration."""
import argparse
import csv
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from eight_heavy56.reference import reference_bits
from eight_heavy56_w4.tile_service import inspect
from gemm_trace.core_overlap import write_rows

CASES = (("w2e4", 2, 4), ("w2e8", 2, 8), ("w4e4", 4, 4))


def summarize(mode, warps, elements, tiles, phases):
    assert [r["tile"] for r in tiles] == list(range(8))
    assert all(r["mapping"] == mode for r in tiles + phases)
    assert all(r["warp_fma_commits"] == 3584 for r in tiles)
    for r in tiles:
        r["before_first_fma"] = r["first_fma_commit"] - r["first_slot_load"]
        r["fma_span_cycles"] = r["last_fma_commit"] - r["first_fma_commit"] + 1
        r["after_last_fma"] = r["last_output_store"] - r["last_fma_commit"]
        assert r["fma_span_cycles"] > 0 and min(r["before_first_fma"], r["after_last_fma"]) >= 0
        assert r["before_first_fma"] + r["fma_span_cycles"] + r["after_last_fma"] == r["consumer_window_cycles"]
    assert [p["phase"] for p in phases] == ["tiles_0_1", "tiles_2_3", "tiles_4_5", "tiles_6_7", "drain"]
    device = phases[-1]["end"]
    scan = sum(r["scan_cycles"] for r in phases)
    work = sum(r["consumer_window_cycles"] for r in tiles)
    work_scan = sum(r["consumer_window_scan"] for r in tiles)
    work_other = sum(r["consumer_window_non_scan"] for r in tiles)
    outside_other = device - scan - work_other
    assert work == work_scan + work_other <= device
    assert 0 <= work_scan <= scan and outside_other >= 0
    gaps = [r["before_slot_load_gap_non_scan"] for r in tiles]
    drain_other = phases[-1]["non_scan_cycles"]
    assert sum(gaps) + drain_other == outside_other
    return dict(mapping=mode, post_warps=warps, elements_per_lane=elements,
                device_cycles=device, scan_cycles=scan, consumer_window_cycles=work,
                consumer_window_scan=work_scan, consumer_window_non_scan=work_other,
                outside_window_scan=scan-work_scan, outside_window_non_scan=outside_other,
                startup_non_scan=gaps[0], within_pair_gap_non_scan=sum(gaps[1::2]),
                next_pair_gap_non_scan=sum(gaps[2::2]), final_drain_non_scan=drain_other,
                summed_before_first_fma=sum(r["before_first_fma"] for r in tiles),
                summed_tile_fma_span=sum(r["fma_span_cycles"] for r in tiles),
                summed_after_last_fma=sum(r["after_last_fma"] for r in tiles),
                warp_fma_commits=sum(r["warp_fma_commits"] for r in tiles),
                last_pair_output_end=phases[-1]["begin"], final_drain_cycles=phases[-1]["cycles"])


def plot(out, summaries, phases):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (ax, pair) = plt.subplots(1, 2, figsize=(10.3, 4), layout="constrained")
    labels = [f"{s['post_warps']} warps\n{s['elements_per_lane']} elements" for s in summaries]
    bottoms = [0] * len(labels)
    for key, legend, color in (("scan_cycles", "L2 scanning", "#486a8c"),
                               ("consumer_window_non_scan", "Consumer window, no scan", "#d99a61"),
                               ("outside_window_non_scan", "Outside window, no scan", "#d5dce3")):
        values = [s[key]/1000 for s in summaries]
        ax.bar(labels, values, bottom=bottoms, label=legend, color=color)
        bottoms = [a+b for a, b in zip(bottoms, values)]
    ax.set_ylabel("Launch to idle (thousand cycles)")
    ax.set_xlabel("Independent elements per lane")
    ax.set_ylim(0, 1.35*max(bottoms))
    ax.legend(frameon=False, loc="upper center", fontsize=9)

    baseline = [r["cycles"] for r in phases if r["mapping"] == "w2e4"]
    for mode, label, offset, color in (("w2e8", "2 warps, 8 elements", -.19, "#137b73"),
                                       ("w4e4", "4 warps, 4 elements", .19, "#657eab")):
        times = [r["cycles"] for r in phases if r["mapping"] == mode]
        saved = [(a-b)/1000 for a, b in zip(baseline, times)]
        pair.bar([i+offset for i in range(5)], saved, .36, color=color, label=label)
    pair.axhline(0, linewidth=.8, color="#414141")
    pair.set_xticks(range(5), ["0–1", "2–3", "4–5", "6–7", "Drain"])
    pair.set_xlabel("Output tile pair or final drain")
    pair.set_ylabel("Thousand cycles saved vs. 2 warps, 4 elements")
    pair.legend(frameon=False, fontsize=9)
    for axis in (ax, pair):
        axis.set_axisbelow(True)
        axis.grid(axis="y", alpha=.2)
        axis.spines[["top", "right"]].set_visible(False)
    fig.savefig(out/"interleave.png", dpi=150)
    plt.close(fig)


def main(out, make_plot):
    raw, expected = reference_bits()
    with (out/"core_instructions.csv").open(newline="") as stream:
        ops = {r["pc"]: r["mnemonic"] for r in csv.DictReader(stream)}
    tiles, phases, summaries = [], [], []
    for mode, warps, elements in CASES:
        lines = (out/f"rtl_{mode}.log").read_text().splitlines()
        assert lines.count(f"BATCH elements_per_lane={elements}") == 1
        assert lines.count(f"HEAVY fmas_per_element=56 post_warps={warps}") == 1
        case_tiles, case_phases = inspect(out, mode, ops, raw, expected, include_input_gaps=True)
        summaries.append(summarize(mode, warps, elements, case_tiles, case_phases))
        tiles.extend(case_tiles)
        phases.extend(case_phases)
    write_rows(out/"tile_service.csv", tiles)
    write_rows(out/"pair_progress.csv", phases)
    write_rows(out/"service_summary.csv", summaries)
    if make_plot:
        plot(out, summaries, phases)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path, nargs="?", default=HERE/"results")
    p.add_argument("--plot", action="store_true")
    args = p.parse_args()
    main(args.out, args.plot)
