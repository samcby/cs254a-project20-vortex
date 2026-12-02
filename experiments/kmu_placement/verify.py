"""Check the requested core assignment against device observations and the baseline."""
import argparse
import csv
from pathlib import Path
import sys

PRIOR = Path(__file__).resolve().parents[1] / "spatial_gemm"
sys.path.insert(0, str(PRIOR))
from summarize import check, fields


def validate(out):
    reference = PRIOR / "results"
    check((out / "effective.txt").read_text().split() ==
          (reference / "effective-gemm.txt").read_text().split(), "Hardware parameters changed")
    check((out / "kernel.sha256").read_text().split()[0] ==
          (reference / "gemm.sha256").read_text().split()[0], "Device binary changed")
    rows = []
    for k in (64, 256):
        cases = [("split", seed, f"split_k{k}_s{seed}") for seed in (1, 2026)]
        cases.append(("fused", 1, f"fused_k{k}"))
        for mode, seed, name in cases:
            base = (reference / f"{mode}_k{k}_s{seed}.log").read_text().splitlines()
            original = fields(base, "RESULT")
            counts = fields(base, "STAGES")
            total = counts["tcu0"] + counts["tcu1"]
            lines = (out / f"{name}.log").read_text().splitlines()
            check(lines and lines[-1] == "PASSED!", name)
            starts = [i for i, line in enumerate(lines) if line.startswith("PLACEMENT ")]
            maps = ["default", "0,1", "1,0", "default", "1,0"] if mode == "split" else ["default"]
            check(len(starts) == len(maps), name)
            for index, (start, expected) in enumerate(zip(starts, maps)):
                group = lines[start:starts[index+1] if index+1 < len(starts) else len(lines)]
                check(fields(group, "PLACEMENT")["requested"] == expected, name)
                s = fields(group, "STAGES")
                r = fields(group, "RESULT")
                for key in ("mode", "M", "N", "K", "seed", "output_hash", "positive", "negative", "zero"):
                    check(r[key] == original[key], (name, index, key))
                check(r["cycles"] == r["cycles1"] > 0, name)
                check(all(r[key] == 0 for key in ("errors", "slot_errors", "flag_errors")), name)
                pair = (1, 0) if expected == "1,0" else (0, 1)
                check((s["core0"], s["core1"]) == pair, (name, expected, s))
                check(s["tiles0"] == s["tiles1"] == (16 if mode == "split" else 8), name)
                physical_counts = (s["tcu0"], s["tcu1"])
                wanted = ((total//2, total//2) if mode == "fused" else
                          (total, 0) if pair == (0, 1) else (0, total))
                check(physical_counts == wanted, (name, index, physical_counts))
                if index == 0:
                    check(r["cycles"] == original["cycles"], f"Default baseline drift: {name}")
                rows.append(dict(mode=mode, K=k, seed=seed, launch=index+1, requested=expected,
                                 cta0_core=pair[0], cta1_core=pair[1], **{key:s[key] for key in
                                 ("tcu0","tcu1","tiles0","tiles1","wait0","wait1")},
                                 cycles=r["cycles"], output_hash=r["output_hash"],
                                 output_errors=r["errors"], slot_errors=r["slot_errors"],
                                 flag_errors=r["flag_errors"], log=f"{name}.log"))
    with (out / "measurements.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"Verified {len(rows)} launches, physical TCU counts, core IDs, outputs and queue state.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    validate(parser.parse_args().out)
