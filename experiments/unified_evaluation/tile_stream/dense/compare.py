"""Compare independent launch lengths, and contrast their boundaries with a long-run prefix."""
import csv
import os
import sys
from pathlib import Path

out = Path(sys.argv[1])
previous = Path(__file__).resolve().parents[1] / "results"
sizes = range(64, 129, 4)

def summaries(directory):
    with (directory / "summary.csv").open() as stream:
        return {(int(r["tiles"]), int(r["seed"]), r["mode"]): r for r in csv.DictReader(stream)}

rows = summaries(out)
assert len(rows) == 4 * len(sizes)
if int(os.environ.get("TILE_STREAM_ROUNDS", "56")) == 56:
    for key, prior in summaries(previous).items():
        if key[0] in (64, 128):
            assert rows[key] == prior, key
with (out / "tile_completions.csv").open() as stream:
    prefix = {(r["mode"], int(r["rank"])): int(r["cycle"]) for r in csv.DictReader(stream)
              if r["tiles"] == "128" and r["seed"] == "1"}

results = []
for n in sizes:
    fused, split = [rows[n, 1, m] for m in ("fused", "split8")]
    def gap(col):
        return int(split[col]) - int(fused[col])
    assert gap("cycles") == gap("last_output") + gap("tail")
    assert all(rows[n, 2026, m]["cycles"] == rows[n, 1, m]["cycles"] for m in ("fused", "split8"))
    results.append(dict(tiles=n, M=n * 16, fused=int(fused["cycles"]), split=int(split["cycles"]),
                        split_minus_fused=gap("cycles"), delta_pct=round(100 * gap("cycles") / int(fused["cycles"]), 5),
                        last_output_delta=gap("last_output"), tail_delta=gap("tail"),
                        flush_delta=gap("flush"), long_run_prefix_delta=prefix["split8", n] - prefix["fused", n]))

with (out / "comparison.csv").open("w", newline="") as stream:
    writer = csv.DictWriter(stream, fieldnames=results[0])
    writer.writeheader()
    writer.writerows(results)

first = next((r["tiles"] for r in results if r["split_minus_fused"] <= 0), None)
stable = next((r["tiles"] for i, r in enumerate(results)
               if all(later["split_minus_fused"] <= 0 for later in results[i:])), None)
print(f"First match or win: {first}; leads or ties at all remaining tested sizes through 128: {stable}")
