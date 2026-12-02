"""Check each RTL launch and account for its shared L2 scan and fence intervals."""
import argparse
import csv
from pathlib import Path

HERE = Path(__file__).resolve().parent


def fields(line):
    return dict(token.split("=", 1) for token in line.split()[1:])


def ticks(history, value, begin, end):
    active = set()
    for (left, state), (right, _) in zip(history, history[1:] + [(end, None)]):
        if state == value:
            active.update(range(max(left, begin), min(right, end)))
    return active


def read_run(out, mode):
    raw = (out / f"rtl_fence_{mode}.log").read_text().splitlines()
    baseline = HERE.parent / "system-results" / ("rtlsim_dpi_fused.log" if mode == "fused" else "rtlsim_dpi_forward.log")
    gold = baseline.read_text().splitlines()
    for prefix in ("PLACEMENT ", "STAGES ", "RESULT "):
        run_row, = [line for line in raw if line.startswith(prefix)]
        ref_row, = [line for line in gold if line.startswith(prefix)]
        assert run_row == ref_row, (prefix, mode, run_row, ref_row)
    assert raw[-1] == "PASSED!"
    begin, = [int(line.split()[1]) for line in raw if line.startswith("RUN_BEGIN ")]
    end, = [int(line.split()[1]) for line in raw if line.startswith("RUN_END ") and line.endswith("busy=0")]
    assert end > begin
    result, = [fields(line) for line in raw if line.startswith("RESULT ")]
    changes = {"SCAN": [[], [], [], []], "ACTIVE": [[], []], "FENCE": [[], []]}
    atomics = []
    for line in raw:
        e = line.split()
        if e and e[0] in changes:
            cycle, unit, state = map(int, e[1:])
            changes[e[0]][unit].append((cycle, state))
        if line.startswith("L2_AMO "):
            row = {key: int(value, 0) for key, value in fields(line).items()}
            assert begin <= row["cycle"] < end
            atomics.append(row)
    busy = [ticks(signal, 1, begin, end) for signal in changes["ACTIVE"]]
    for seen, key in zip(busy, ("cycles", "cycles1")):
        assert len(seen) == int(result[key]), (len(seen), result[key])
    fences = [ticks(signal, 1, begin, end) for signal in changes["FENCE"]]
    scan = set.union(*(ticks(signal, 3, begin, end) for signal in changes["SCAN"]))
    lock = fences[0] | fences[1]
    window = set(range(begin, end))
    union = busy[0] | busy[1]
    summary = dict(mode=mode, begin=begin, end=end, duration=end-begin, active0=len(busy[0]), active1=len(busy[1]),
                   any_active=len(union), both_active=len(busy[0] & busy[1]), no_core_active=len(window-union),
                   fence0=len(fences[0]), fence1=len(fences[1]), both_fence=len(fences[0] & fences[1]),
                   either_fence=len(lock), any_l2_scan=len(scan), fence_with_scan=len(scan & lock),
                   fence_without_scan=len(lock-scan), scan_without_fence=len(scan-lock),
                   neither=len(window-(lock|scan)))
    for core, history in enumerate(changes["FENCE"]):
        summary[f"fence_starts{core}"] = sum(begin <= cycle < end and state == 1 for cycle, state in history)
    sweep_counts = [sum(begin <= cycle < end and state == 3 for cycle, state in bank)
                    for bank in changes["SCAN"]]
    assert len(set(sweep_counts)) == 1, sweep_counts
    summary["scan_starts_per_bank"] = sweep_counts[0]
    assert sum(summary[k] for k in ("fence_with_scan", "fence_without_scan", "scan_without_fence", "neither")) == end-begin
    if mode == "fused":
        assert not atomics
        assert not lock
        return summary, [], []
    pubs = [row for row in atomics if row["op"] == 3]
    assert len(pubs) == 8
    base = min(row["addr"] for row in pubs)
    tile_rows = []
    episodes = []
    previous_ready = begin
    for seq in range(1, 5):
        slot = (seq-1) % 2
        ready = base + slot*128
        ack = ready+256
        def publication(addr, port):
            t, = [row for row in pubs if row["port"] == port and row["addr"] == addr and row["rhs"] == seq]
            assert t["old"] == max(seq-2, 0) and t["new"] == seq
            return t["cycle"]
        def first_read(addr, port, lo):
            return next(row["cycle"] for row in atomics if row["op"] == 2 and row["port"] == port
                        and row["addr"] == addr and row["old"] == row["new"] == seq and row["cycle"] >= lo)
        published = publication(ready, 0)
        read = first_read(ready, 2, published)
        acknowledged = publication(ack, 2)
        assert published < read < acknowledged
        for core, lower, upper in ((0, previous_ready, published), (1, read, acknowledged)):
            history = changes["FENCE"][core]
            segments = [(left, right) for (left, state), (right, _) in zip(history, history[1:])
                        if state == 1 and lower <= left < right <= upper]
            for index, (left, right) in enumerate(segments, 1):
                edges = set(range(left, right))
                episodes.append(dict(tile=seq-1, sequence=seq, slot=slot, core=core, ordinal=index,
                                     begin=left, end=right, cycles=right-left,
                                     other_core_fence_overlap=len(edges & fences[1-core]),
                                     l2_scan_overlap=len(edges & scan),
                                     bank0_scan_starts=sum(left <= cycle < right and state == 3
                                                           for cycle, state in changes["SCAN"][0])))
        previous_ready = published
        consumer_window = set(range(read, acknowledged))
        tile_rows.append(dict(tile=seq-1, sequence=seq, slot=slot, ready_l2=published, ready_poll_l2=read, ack_l2=acknowledged,
                              ack_poll_l2=first_read(ack, 0, acknowledged) if seq <= 2 else "",
                              consumer_read_to_ack=acknowledged-read,
                              producer_fence_read_to_ack=len(fences[0] & consumer_window),
                              consumer_fence_read_to_ack=len(fences[1] & consumer_window),
                              both_fence_read_to_ack=len(fences[0] & fences[1] & consumer_window),
                              either_fence_read_to_ack=len(lock & consumer_window),
                              scan_read_to_ack=len(scan & consumer_window)))
    for core in (0, 1):
        per_core = [e for e in episodes if e["core"] == core]
        assert len(per_core) == summary[f"fence_starts{core}"]
        assert sum(e["cycles"] for e in per_core) == len(fences[core])
    return summary, tile_rows, episodes


def write(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path, nargs="?", default=HERE / "results")
    out = p.parse_args().out
    fused, _, _ = read_run(out, "fused")
    split, tiles, episodes = read_run(out, "split")
    write(out / "rtl_fence_windows.csv", [fused, split])
    write(out / "rtl_fence_tiles.csv", tiles)
    write(out / "rtl_fence_intervals.csv", episodes)
    print(fused, split, *tiles, sep="\n")
