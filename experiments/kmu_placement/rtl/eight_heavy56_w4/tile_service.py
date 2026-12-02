"""Locate consumer work, pair completion, and the final drain in the RTL traces."""
import argparse
from bisect import bisect_left
import csv
import gzip
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from batched_publish.slot_reuse import fields
from eight_heavy56.analyze import fma_pcs
from eight_heavy56.reference import reference_bits
from eight_heavy56.tile_progress import analyze as verify_slots, one_line
from factorial_queue_eight.analyze import scan_spans
from gemm_trace.core_overlap import write_rows


def inspect(out, mode, ops, raw, expected, *, include_input_gaps=False):
    tiles = verify_slots(out, mode, ops, raw, expected, paired=True)
    lines = (out / f"rtl_{mode}.log").read_text().splitlines()
    start = int(one_line(lines, "RUN_BEGIN ").split()[1])
    finish = one_line(lines, "RUN_END ")
    assert finish.endswith("busy=0")
    cycles = int(finish.split()[1]) - start
    spans, _ = scan_spans(lines, start, start + cycles)
    spans = [(a-start, b-start) for a, b in spans]

    def scanned(a, b):
        return sum(max(0, min(b, hi) - max(a, lo)) for lo, hi in spans)

    pcs = fma_pcs(out)
    commits = []
    with gzip.open(out / f"core_{mode}.log.gz", "rt") as trace:
        for line in trace:
            if line.startswith("CORE event=commit "):
                e = fields(line)
                if e["pc"] in pcs:
                    assert e["core"] == "1" and e["wb"] == "1" and int(e["mask"], 16) == 0xffffffff
                    commits.append(int(e["cycle"]) - start)
    assert commits == sorted(commits)
    all_commits = 0
    previous_end = 0
    for tile in tiles:
        begin = tile["first_slot_load"]
        end = tile["last_output_store"] + 1
        assert previous_end <= begin < end
        if include_input_gaps:
            tile["before_slot_load_gap"] = begin - previous_end
            tile["before_slot_load_gap_non_scan"] = begin - previous_end - scanned(previous_end, begin)
        previous_end = end
        i, j = bisect_left(commits, begin), bisect_left(commits, end)
        assert j - i == 64 * 32 * 56 // 32
        all_commits += j - i
        scan = scanned(begin, end)
        tile.update(first_fma_commit=commits[i], last_fma_commit=commits[j-1],
                    warp_fma_commits=j-i, consumer_window_cycles=end-begin,
                    consumer_window_scan=scan, consumer_window_non_scan=end-begin-scan)
    assert all_commits == len(commits)

    phases = []
    begin = 0
    # Boundaries follow the cycle containing the last observed output write of each pair.
    for label, end in [(f"tiles_{i-1}_{i}", tiles[i]["last_output_store"]+1) for i in range(1, 8, 2)] + [("drain", cycles)]:
        scan = scanned(begin, end)
        assert begin < end
        phases.append(dict(mapping=mode, phase=label, begin=begin, end=end, cycles=end-begin,
                           scan_cycles=scan, non_scan_cycles=end-begin-scan))
        begin = end
    assert sum(p["cycles"] for p in phases) == cycles
    assert sum(p["scan_cycles"] for p in phases) == scanned(0, cycles)
    return tiles, phases


def plot(out, phases, warps=(4, 8)):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(9.8, 3.6), layout="constrained")
    groups = [[r for r in phases if r["mapping"] == f"w{n}"] for n in reversed(warps)]
    labels = [f"{n} warps" for n in reversed(warps)]
    scans = [sum(r["scan_cycles"] for r in g)/1000 for g in groups]
    rest = [sum(r["non_scan_cycles"] for r in g)/1000 for g in groups]
    ax, curve = axes
    ax.bar(labels, scans, label="Any L2 bank scanning", color="#486a8c")
    ax.bar(labels, rest, bottom=scans, label="No L2 bank scanning", color="#bfcddb")
    ax.set_ylabel("Launch to idle (thousand cycles)")
    totals = [scan + other for scan, other in zip(scans, rest)]
    if min(totals) > 0.85 * max(totals):
        ax.set_ylim(0, 1.25 * max(totals))
    ax.legend(frameon=False)
    for g, name, mark in zip(groups, labels, ("o", "s")):
        curve.plot(range(1, 6), [r["end"]/1000 for r in g], marker=mark, label=name)
    curve.set_xticks(range(1, 6), ["0–1", "2–3", "4–5", "6–7", "Idle"])
    curve.set_xlabel("Output tile pair completed")
    curve.set_ylabel("Time since launch (thousand cycles)")
    curve.legend(frameon=False)
    for axis in axes:
        axis.set_axisbelow(True)
        axis.grid(axis="y", alpha=.2)
        axis.spines[["top", "right"]].set_visible(False)
    fig.savefig(out / "consumer_warps.png", dpi=150)
    plt.close(fig)


def main(out, make_plot, warps=(4, 8)):
    raw, expected = reference_bits()
    with (out / "core_instructions.csv").open(newline="") as stream:
        ops = {r["pc"]: r["mnemonic"] for r in csv.DictReader(stream)}
    tiles, phases = [], []
    for n in warps:
        new_tiles, new_phases = inspect(out, f"w{n}", ops, raw, expected)
        tiles.extend(new_tiles)
        phases.extend(new_phases)
    write_rows(out / "tile_service.csv", tiles)
    write_rows(out / "pair_progress.csv", phases)
    if make_plot:
        plot(out, phases, warps)


def cli(results, warps):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path, nargs="?", default=results)
    p.add_argument("--plot", action="store_true")
    args = p.parse_args()
    main(args.out, args.plot, warps)


if __name__ == "__main__":
    cli(HERE / "results", (4, 8))
