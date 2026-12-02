"""Rebuild the warp handoff comparison from validated SimX launches."""
import argparse
import csv
from pathlib import Path

HERE = Path(__file__).resolve().parent


def expected_cases():
    yield "warp_tile_queue", 2, 37, 1, 32, "tail"
    for seed in (1, 2026):
        yield "warp_tile_queue", 2, 2048, seed, 32, "main"
        yield "cross_core_queue", 2, 2048, seed, 1, "original"
        yield "warp_tile_queue", 2, 2048, seed, 1, "main"
    for width in (8, 16):
        yield "warp_tile_queue", 2, 2048, 1, width, "scale"
    for depth in (1, 4):
        yield "warp_tile_queue", depth, 2048, 1, 32, "depth"
    for width in (1, 32):
        yield "warp_tile_queue", 2, 0, 1, width, "empty"
    yield "warp_tile_queue", 2, 2048, 1, 32, "repeat"


def summarize(root):
    archived = HERE / "results" / "bypass"
    if (root / "effective_flags.txt").read_text().split() != (archived / "effective_flags.txt").read_text().split():
        raise ValueError("Effective configuration differs from scalar baseline")
    rows = []
    repeated = {}
    for app, depth, words, seed, width, tag in expected_cases():
        log = root / f"{app}_d{depth}_w{words}_s{seed}_l{width}_{tag}.log"
        scalar = app == "cross_core_queue"
        prefix = "QUEUE " if scalar else "WARP "
        lines = [line for line in log.read_text().splitlines() if line.startswith(prefix)]
        if len(lines) != 1:
            raise ValueError(f"Missing unique measurement in {log}")
        r = {k: int(v) for k, v in (field.split("=") for field in lines[0].split()[1:])}
        checks = dict(depth=depth, words=words, seed=seed, p_done=32, c_done=32, p_core=0, c_core=1,
                      timeouts=0, prime_errors=0, digest_errors=0, word_errors=0, flag_errors=0)
        if scalar:
            checks["l1"] = 0
            prior = archived / f"d{depth}_w{words}_s{seed}.log"
            if lines[0] not in prior.read_text().splitlines():
                raise ValueError(f"Scalar result differs from previous study in {log}")
        else:
            checks.update(width=width, coverage_errors=0)
        if any(r[k] != v for k, v in checks.items()) or min(r["first_cycles"], r["steady24_cycles"]) <= 0:
            raise ValueError(f"Unexpected result in {log}")
        if words == 2048 and depth == 2 and width == 32:
            repeated[seed, tag] = r
        rows.append(dict(app=app, tag=tag, width=width, depth=depth, words=words, seed=seed,
                         first_cycles=r["first_cycles"], steady24_cycles=r["steady24_cycles"],
                         cycles_per_tile=round(r["steady24_cycles"] / 24, 3),
                         p_poll=r["p_poll"], c_poll=r["c_poll"], log=log.name))
    if repeated[1, "main"] != repeated[1, "repeat"]:
        raise ValueError("Repeat disagrees with first measurement")
    with (root / "measurements.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(row["tag"], row["width"], row["depth"], row["words"], row["seed"], row["cycles_per_tile"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    summarize(parser.parse_args().output)
