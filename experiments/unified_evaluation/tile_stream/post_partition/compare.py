"""Validate every output against the fixed R64 reference and select one pilot winner."""
import csv
from pathlib import Path
import sys

out = Path(sys.argv[1])
archive = Path(__file__).resolve().parents[1] / "fma_sensitivity/r64"

def read(folder):
    with (folder / "summary.csv").open() as stream:
        return {(int(r["tiles"]), r["mode"], int(r["seed"])): r for r in csv.DictReader(stream)}

def write(name, rows):
    with (out / name).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)

ref = read(archive)
def compare(folder, scheme):
    data = read(folder)
    assert (folder / "effective.txt").read_text() == (archive / "effective.txt").read_text()
    for key, row in data.items():
        assert row["output_hash"] == ref[key]["output_hash"], (folder, key)
        if scheme == "original":
            assert row == ref[key]
    rows = []
    for n in sorted({key[0] for key in data}):
        split, fused = [data[n, mode, 1] for mode in ("split8", "fused")]
        cycles = int(split["cycles"])
        baseline = int(ref[n, "fused", 1]["cycles"])
        rows.append(dict(scheme=scheme, tiles=n, split=cycles, paired_fused=int(fused["cycles"]),
                         original_fused=baseline, vs_paired_cycles=cycles-int(fused["cycles"]),
                         vs_original_fused_cycles=cycles-baseline, vs_original_split_cycles=cycles-int(ref[n, "split8", 1]["cycles"]),
                         middle=split["middle50"], producer_wait=split["producer_wait"], consumer_wait=split["consumer_wait"],
                         tail=split["tail"], transfers=n*32, output_hash=split["output_hash"]))
    return rows

pilot = []
for scheme in ("original", "p0", "p4", "p8", "p16"):
    [row] = compare(out / scheme, scheme)
    assert row["tiles"] == 128
    pilot.append(row)
write("pilot.csv", pilot)
eligible = [r for r in pilot[1:] if max(r["vs_original_fused_cycles"], r["vs_paired_cycles"]) < 0]
winner = min(eligible, key=lambda r: r["split"])["scheme"] if eligible else "none"
print(winner)
if "--dense" in sys.argv:
    dense = compare(out / f"dense-{winner}", winner)
    assert [r["tiles"] for r in dense] == list(range(64, 129, 4))
    assert dense[-1] == next(r for r in pilot if r["scheme"] == winner)
    write("dense.csv", dense)
    for metric in ("vs_paired_cycles", "vs_original_fused_cycles"):
        first = next((r["tiles"] for r in dense if r[metric] <= 0), None)
        stable = next((r["tiles"] for i, r in enumerate(dense) if all(q[metric] <= 0 for q in dense[i:])), None)
        print(metric, "first", first, "stable", stable)

