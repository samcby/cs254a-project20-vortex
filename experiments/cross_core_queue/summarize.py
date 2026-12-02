"""Check a complete cross-core matrix and write one measurement per launch."""
import argparse
import csv
from pathlib import Path


def load_case(root, cache, depth, words, seed):
    variant = "l1" if cache else "bypass"
    path = root / variant / f"d{depth}_w{words}_s{seed}.log"
    records = [line for line in path.read_text().splitlines() if line.startswith("QUEUE ")]
    if len(records) != 1:
        raise ValueError(f"Expected one completed launch in {path}")
    row = dict(item.split("=") for item in records[0].split()[1:])
    data = {key: int(value) for key, value in row.items()}
    expected = dict(l1=cache, depth=depth, words=words, seed=seed, p_done=32, c_done=32,
                    flag_errors=0, timeouts=0, prime_errors=0)
    if any(data[key] != value for key, value in expected.items()) or {data["p_core"], data["c_core"]} != {0, 1}:
        raise ValueError(f"Incorrect launch, placement or protocol in {path}")
    cached_errors = {0: (0, 0, 0), 1: (32, 32, 32), 256: (8192, 8192, 8192),
                     2048: (65536, 63488, 0)}
    errors = cached_errors[words][(1, 2, 4).index(depth)] if cache else 0
    if data["word_errors"] != errors or data["digest_errors"] != (32 if errors else 0):
        raise ValueError(f"Payload result differs from archived measurement in {path}")
    if errors and data["first_bad_value"] != 0xaaaaaaaa:
        raise ValueError(f"First stale value differs from archived measurement in {path}")
    if min(data["first_cycles"], data["steady24_cycles"]) <= 0:
        raise ValueError(f"Missing timing in {path}")
    data["steady_cycles_per_item"] = round(data["steady24_cycles"] / 24, 2)
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    root = parser.parse_args().root
    rows = [load_case(root, cache, depth, words, seed)
            for cache in (1, 0) for words in (0, 1, 256, 2048)
            for depth in (1, 2, 4) for seed in (1, 2026)]
    hashes = [(root / variant / "kernel.sha256").read_text().split()[0] for variant in ("l1", "bypass")]
    if hashes[0] != hashes[1]:
        raise ValueError("Different device binaries in the two configurations")
    with (root / "measurements.csv").open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(rows)} complete launches, {sum(row['word_errors'] > 0 for row in rows)} with payload mismatches")
    for row in rows:
        if row["seed"] == 1:
            print(*(row[key] for key in ("l1", "words", "depth", "word_errors", "digest_errors", "steady_cycles_per_item")))


if __name__ == "__main__":
    main()
