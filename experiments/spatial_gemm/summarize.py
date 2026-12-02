"""Validate queue controls, output parity and repeatability before exporting device cycles."""
import argparse
import csv
from pathlib import Path


def fields(lines, label):
    matches = [line for line in lines if line.startswith(label + " ")]
    if len(matches) != 1:
        raise ValueError(f"Expected one {label} record")
    return {key: int(value) if value.isdecimal() else value
            for key, value in (field.split("=") for field in matches[0].split()[1:])}


def check(condition, message):
    if not condition:
        raise ValueError(message)


def summarize(root):
    cfg = (root / "effective-gemm.txt").read_text().split()
    check(cfg == (root / "effective-queue.txt").read_text().split(), "Different device configurations")
    for name, value in dict(EXT_TCU_ENABLED=1, EXT_DXA_ENABLED=1, TCU_WGMMA_ENABLED=1,
                            NUM_CORES=2, NUM_CLUSTERS=1, ISSUE_WIDTH=4, NUM_TCU_BLOCKS=4,
                            DCACHE_ENABLED=0, L2_ENABLED=1, NUM_THREADS=32, NUM_WARPS=8).items():
        check(f"-DVX_CFG_{name}={value}" in cfg, name)
    for seed in (1, 2026):
        q = fields((root / f"queue_s{seed}.log").read_text().splitlines(), "WARP")
        expected = dict(width=32, depth=2, words=2048, seed=seed, p_core=0, c_core=1,
                        p_done=32, c_done=32, timeouts=0, prime_errors=0, word_errors=0,
                        digest_errors=0, coverage_errors=0, flag_errors=0)
        check(all(q[k] == v for k, v in expected.items()), f"queue seed {seed}")
        print(f"Queue seed {seed} cycles/tile {q['steady24_cycles']/24:.3f}")

    rows = []
    for k in (64, 256):
        first = {}
        for tag, seed in (("s1", 1), ("s2026", 2026), ("repeat", 1)):
            group = []
            for mode in ("fused", "split", "one_cta"):
                path = root / f"{mode}_k{k}_{tag}.log"
                lines = path.read_text().splitlines()
                check(lines[-1] == "PASSED!", path)
                r = fields(lines, "RESULT")
                stage = fields(lines, "STAGES")
                expected = dict(mode=mode, M=256, N=128, K=k, seed=seed, errors=0, slot_errors=0, flag_errors=0)
                check(all(r[key] == v for key, v in expected.items()), path)
                check(r["cycles"] == r["cycles1"] > 0, path)
                check(sum(r[x] for x in ("positive", "negative", "zero")) == 32768, path)
                if tag == "repeat":
                    check((r, stage) == first[mode], f"Repeat mismatch in {path}")
                elif tag == "s1":
                    first[mode] = r, stage
                group.append((r["output_hash"], stage["tcu0"] + stage["tcu1"]))
                rows.append(dict(tag=tag, **r, **stage, log=path.name))
            check(len(set(group)) == 1, f"Output or total TCU count mismatch for K={k}, {tag}")
        print(f"K={k} split/fused {first['split'][0]['cycles']/first['fused'][0]['cycles']:.4f}")
    with (root / "measurements.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    summarize(parser.parse_args().results)
