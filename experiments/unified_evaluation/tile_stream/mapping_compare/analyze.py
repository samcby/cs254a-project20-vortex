"""Compare equal-work mappings using full launches and last-output-store timestamps."""
import csv
import itertools
import sys
from pathlib import Path

SIZES = (96, 100, 128)
MODES = ("fused", "split8", "intra1", "intra2")
SEEDS = (1, 2026)
REFERENCE = Path(__file__).resolve().parents[1] / "post_partition/results/dense-p4"


def records(lines, tag):
    return [line.split()[1:] for line in lines if line.startswith(tag + " ")]


def counters(lines, tag):
    [fields] = records(lines, tag)
    return dict(field.split("=") for field in fields)


def analyze_pair(out, n, mode, seed, previous):
    name = f"n{n}_s{seed}_{mode}"
    stock, trace = [(out / f"{name}_{profile}.log").read_text().splitlines()
                    for profile in ("stock", "trace")]
    assert "PASSED!" in stock and "PASSED!" in trace, name
    assert not records(stock, "OUT"), (name, "expected a stock simulator")
    stage, balance, verify = [counters(stock, tag) for tag in ("STAGE", "BALANCE", "VERIFY")]
    assert (stage, balance, verify) == tuple(counters(trace, tag)
                                            for tag in ("STAGE", "BALANCE", "VERIFY")), name
    assert verify["mode"] == stage["name"] == mode, name
    assert int(verify["K"]) == 256 and int(verify["seed"]) == seed and int(balance["rounds"]) == 64, name
    errors = ("errors", "raw_errors", "pack_errors", "slot_errors", "flag_errors")
    assert all(int(verify[k]) == 0 for k in errors), name
    assert verify["hash"] == previous[n, "fused", seed]["output_hash"], name
    assert verify["core0"] == "0" and verify["core1"] == "1", name
    tiles_per_cta = n if mode == "split8" else n // 2
    assert int(verify["tiles0"]) == int(verify["tiles1"]) == tiles_per_cta, name
    tcu = tuple(int(stage[k]) for k in ("tcu0", "tcu1"))
    assert tcu == ((n * 2048, 0) if mode == "split8" else (n * 1024, n * 1024)), name
    assert int(stage["transfers"]) == 32 * n, name

    end = int(stage["cycles"])
    events = [tuple(map(int, fields)) for fields in records(trace, "OUT")]
    assert sorted(tile for _, _, tile in events) == list(range(n)), name
    assert all(core == (1 if mode == "split8" else tile % 2) for _, core, tile in events), name
    times = [cycle for cycle, _, _ in events]
    assert times == sorted(times) and 0 < times[0] <= times[-1] < end, name
    flush_events = [line.split() for line in trace if line.startswith(("FLUSH_START ", "FLUSH_END "))]
    assert flush_events and len(flush_events) % 2 == 0, name
    flush_ticks = 0
    last = times[-1]
    for start, finish in zip(flush_events[::2], flush_events[1::2]):
        assert start[0] == "FLUSH_START" and finish[0] == "FLUSH_END", name
        assert last <= int(start[1]) <= int(finish[1]), name
        last = int(finish[1])
        flush_ticks += last - int(start[1])
    assert last == end, name

    q1, q3 = n // 4, 3 * n // 4  # One-based completion ranks, as in the preceding sweep.
    reads, writes = int(stage["reads"]), int(stage["writes"])
    stats = dict(cycles=end, middle50=(times[q3-1] - times[q1-1]) / (q3-q1),
                 first_output=times[0], second_output=times[1], last_output=times[-1],
                 tail=end-times[-1], flush=flush_ticks, dram_reads=reads, dram_writes=writes,
                 dram_block_kib=(reads+writes)/16, tcu0=tcu[0], tcu1=tcu[1],
                 dxa_transfers=int(stage["transfers"]), dxa_worker_cycles=int(stage["worker_cycles"]))
    # Only split8 polls the inter-core queue. Local barriers use a separate observer.
    stats["producer_poll"] = int(balance["producer_wait"]) if mode == "split8" else ""
    stats["consumer_poll"] = int(balance["consumer_wait"]) if mode == "split8" else ""
    return stats, verify["hash"], events


def save(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def main(out):
    assert (out / "effective.txt").read_text() == (REFERENCE / "effective.txt").read_text()
    with (REFERENCE / "summary.csv").open() as stream:
        previous = {(int(r["tiles"]), r["mode"], int(r["seed"])): r for r in csv.DictReader(stream)}
    summaries, outputs = [], []
    timings = {}
    for n, mode in itertools.product(SIZES, MODES):
        check_seed = None
        hashes = set()
        for seed in SEEDS:
            stats, output_hash, events = analyze_pair(out, n, mode, seed, previous)
            if check_seed is not None:
                assert (stats, events) == check_seed, (n, mode, "timings differ across seeds")
            check_seed = (stats, events)
            hashes.add(output_hash)
            summaries.append(dict(tiles=n, mode=mode, seed=seed, output_hash=output_hash, **stats))
            outputs.extend(dict(tiles=n, mode=mode, seed=seed, rank=i, tile=tile, core=core, cycle=cycle)
                           for i, (cycle, core, tile) in enumerate(events, 1))
        assert len(hashes) == len(SEEDS), (n, mode, "expected distinct inputs")
        timings[n, mode] = stats
    comparisons = []
    for n, mode in itertools.product(SIZES, MODES):
        stats = timings[n, mode]
        baseline = timings[n, "fused"]["cycles"]
        old = previous.get((n, mode, 1))
        comparisons.append(dict(tiles=n, mode=mode, cycles=stats["cycles"], middle50=stats["middle50"],
                                first_output=stats["first_output"], tail=stats["tail"],
                                delta_vs_fused=stats["cycles"]-baseline,
                                pct_vs_fused=100*(stats["cycles"]-baseline)/baseline,
                                delta_vs_split=stats["cycles"]-timings[n, "split8"]["cycles"],
                                delta_vs_archived_same_mode=stats["cycles"]-int(old["cycles"]) if old else "",
                                dram_block_kib=stats["dram_block_kib"]))
    save(out / "summary.csv", summaries)
    save(out / "comparison.csv", comparisons)
    save(out / "tile_completions.csv", outputs)
    for n in SIZES:
        print(n, sorted((timings[n, mode]["cycles"], mode) for mode in MODES))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
