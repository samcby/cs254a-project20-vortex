"""Measure output-slot waits on each core from SimX barrier-arrival timestamps."""
import csv
import re
import sys
from collections import defaultdict
from pathlib import Path


def slot_waits(lines, mode, tiles):
    if mode not in ("intra1", "intra2"):
        return []
    post = range(5, 6 if mode == "intra1" else 7)
    gemm = range(4)
    arrivals = defaultdict(list)
    stores = {}
    for line in lines:
        if line.startswith("SLOT "):
            cycle, core, barrier, warp = map(int, line.split()[1:])
            arrivals[core, barrier, warp].append(cycle)
        elif line.startswith("OUT "):
            cycle, core, tile = map(int, line.split()[1:])
            assert tile not in stores and tile % 2 == core, (mode, core, tile)
            stores[tile] = cycle
    assert sorted(stores) == list(range(tiles)), (mode, tiles, "Y stores")
    roles = (*gemm, *post)
    assert set(arrivals) == {(c, b, w) for c in (0, 1) for b in (4, 6) for w in roles}
    for key, times in arrivals.items():
        assert len(times) == tiles // 2 and times == sorted(times), (mode, tiles, key)

    rows = []
    for core in (0, 1):
        previous_free = 0
        for ordinal in range(tiles // 2):
            def all_arrived(barrier, warps):
                return max(arrivals[core, barrier, w][ordinal] for w in warps)
            tile = 2 * ordinal + core
            publish = all_arrived(4, gemm)
            want_ready = all_arrived(4, post)
            release = all_arrived(6, post)
            want_free = all_arrived(6, gemm)
            assert previous_free <= publish <= want_free, (mode, tile, "producer")
            assert max(publish, want_ready) <= stores[tile] <= release, (mode, tile, "consumer")
            previous_free = max(want_free, release)
            rows.append(dict(core=core, ordinal=ordinal, tile=tile,
                             producer_publish=publish, consumer_want_ready=want_ready,
                             consumer_release=release, producer_want_free=want_free,
                             producer_wait_free=max(0, release-want_free),
                             consumer_wait_ready=max(0, publish-want_ready),
                             final_drain=(ordinal == tiles // 2 - 1)))
    return rows


def save(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def analyze(out):
    logs = {}
    for path in out.glob("n*_s*_intra*_trace.log"):
        match = re.fullmatch(r"n(\d+)_s(\d+)_(intra[12])_trace\.log", path.name)
        if match:
            size, seed, mode = match.groups()
            logs[int(size), mode, int(seed)] = path
    sizes = sorted({n for n, _, _ in logs})
    assert sizes and set(logs) == {(n, m, s) for n in sizes for m in ("intra1", "intra2") for s in (1, 2026)}
    records, summaries = [], []
    first_seed = {}
    for (tiles, mode, seed), path in sorted(logs.items()):
        with path.open() as lines:
            rows = slot_waits(lines, mode, tiles)
        if seed == 1:
            first_seed[tiles, mode] = rows
        else:
            assert rows == first_seed[tiles, mode], (path, "barrier traces differ by seed")
        common = dict(tiles=tiles, mode=mode, seed=seed)
        records.extend(dict(**common, **r) for r in rows)
        for core in (0, 1):
            core_rows = [r for r in rows if r["core"] == core]
            producer = [r["producer_wait_free"] for r in core_rows]
            consumer = [r["consumer_wait_ready"] for r in core_rows]
            summaries.append(dict(**common, core=core, producer_wait_free=sum(producer),
                                  producer_reuse_wait=sum(producer[:-1]), producer_final_drain=producer[-1],
                                  consumer_wait_ready=sum(consumer), consumer_first_ready=consumer[0],
                                  consumer_remaining_ready=sum(consumer[1:])))
    save(out / "slot_waits.csv", records)
    save(out / "wait_summary.csv", summaries)


if __name__ == "__main__":
    analyze(Path(sys.argv[1]))
