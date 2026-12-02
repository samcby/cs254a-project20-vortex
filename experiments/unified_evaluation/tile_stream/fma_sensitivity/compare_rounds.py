"""Compare the archived 56-FMA reference with two independent launch sweeps."""
import csv
import sys
from pathlib import Path

out = Path(sys.argv[1])
reference = Path(__file__).resolve().parents[1] / "dense/results"
archives = {48: out / "r48", 56: reference, 64: out / "r64"}
sizes = list(range(64, 129, 4))

def read(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))

def write(filename, rows):
    with (out / filename).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)

measurements, thresholds = [], []
for rounds, folder in archives.items():
    assert (folder / "effective.txt").read_bytes() == (reference / "effective.txt").read_bytes()
    archived_hash = reference.parents[2] / "stage_balance/wide" / f"r{rounds}.sha256"
    assert (folder / "kernel.sha256").read_text().split() == archived_hash.read_text().split()
    comparisons = read(folder / "comparison.csv")
    assert [int(row["tiles"]) for row in comparisons] == sizes
    summaries = {(int(r["tiles"]), r["mode"], int(r["seed"])): r for r in read(folder / "summary.csv")}
    winning = []
    for row in comparisons:
        tiles = int(row["tiles"])
        fused, split = [summaries[tiles, m, 1] for m in ("fused", "split8")]
        for seed in (1, 2026):
            assert summaries[tiles, "fused", seed]["cycles"] == row["fused"]
            assert summaries[tiles, "split8", seed]["cycles"] == row["split"]
        if int(row["split_minus_fused"]) <= 0:
            winning.append(tiles)
        measurements.append(dict(fma=rounds, tiles=tiles, fused_cycles=row["fused"], split_cycles=row["split"],
                                 delta_cycles=row["split_minus_fused"], delta_pct=row["delta_pct"],
                                 fused_middle_cycles_per_tile=fused["middle50"],
                                 split_middle_cycles_per_tile=split["middle50"],
                                 split_producer_wait=split["producer_wait"], split_consumer_wait=split["consumer_wait"],
                                 last_output_delta=row["last_output_delta"], tail_delta=row["tail_delta"]))
    stable = next((n for i, n in enumerate(sizes) if all(s in winning for s in sizes[i:])), None)
    thresholds.append(dict(fma=rounds, wins_or_ties=len(winning), total=len(sizes),
                           first_match_or_win=winning[0] if winning else "", stable_through_128=stable))
write("measurements.csv", measurements)
write("thresholds.csv", thresholds)
for row in thresholds:
    print(row)
