"""Validate the eight-tile factorial and compare both launch lengths on the same RTL."""
import argparse
import csv
from itertools import groupby
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from batched_publish.analyze import fields, host_check, write
from factorial_queue.analyze import POLICIES, effects, main as analyze_factorial, verify_inputs
from factorial_queue_eight.run_rtl import check_eight

EIGHT_TILE_HASH = "15631502380917375781"
MEASURES = ("device_cycles", "any_l2_scan_cycles", "cycles_without_l2_scan", "producer_wait_counter",
            "producer_l2_poll_cycles", "bank0_scans")
CONTRASTS = ("publish_saving_if_single_ack", "publish_saving_if_paired_ack",
             "ack_saving_if_single_publish", "ack_saving_if_paired_publish",
             "observed_combined_saving", "extra_saving_over_additivity")


def table(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def scan_spans(lines, launch, idle):
    """Independently integrate the four bank state machines, grouping edges at the same tick."""
    states = {}
    events = [tuple(map(int, line.split()[1:])) for line in lines if line.startswith("SCAN ")]
    assert all(a[0] <= b[0] for a, b in zip(events, events[1:]))
    intervals = []
    previous = launch
    for tick, changes in groupby(events, key=lambda event: event[0]):
        if tick > launch:
            assert len(states) == 4
            if 3 in states.values():
                intervals.append((previous, min(tick, idle)))
        if tick >= idle:
            break
        for _, bank, state in changes:
            assert bank in range(4)
            states[bank] = state
        previous = max(tick, launch)
    else:
        if 3 in states.values():
            intervals.append((previous, idle))
    starts = [t for t, bank, state in events if launch <= t < idle and bank == 0 and state == 3]
    return intervals, starts


def ack_windows(out, count, policy, case, handoffs):
    lines = (out / f"rtl_{policy}.log").read_text().splitlines()
    if count == 8:
        for raw in (lines, (out / f"simx_{policy}.log").read_text().splitlines()):
            check_eight(raw)
        assert EIGHT_TILE_HASH == str(case["output_hash"])
    else:
        result = host_check(lines)
        assert result["output_hash"] == str(case["output_hash"])
    launch, idle = case["launch_edge"], case["idle_edge"]
    assert f"RUN_BEGIN {launch}" in lines and f"RUN_END {idle} busy=0" in lines
    spans, starts = scan_spans(lines, launch, idle)
    amos = [fields(line) for line in lines if line.startswith("L2_AMO ")]
    acks = [(int(a["rhs"], 0), int(a["cycle"], 0)) for a in amos if a["port"] == "2" and a["op"] == "3"]
    assert [seq for seq, _ in acks] == list(range(1, count+1))
    assert [tick-launch for _, tick in acks] == [int(r["ack_publish"]) for r in handoffs]
    cuts = [launch] + [tick for _, tick in acks] + [idle]
    rows = []
    for i, (begin, end) in enumerate(zip(cuts, cuts[1:])):
        scan = sum(max(0, min(end, right)-max(begin, left)) for left, right in spans)
        duration = end-begin
        assert 0 <= scan <= duration and duration > 0
        rows.append(dict(tiles=count, policy=policy, window=f"to_ack_{i}" if i<count else "drain",
                         begin=begin-launch, end=end-launch, cycles=duration, any_l2_scan_cycles=scan,
                         cycles_without_l2_scan=duration-scan,
                         bank0_scan_starts=sum(begin <= t < end for t in starts)))
    for field, metric in (("cycles", "device_cycles"), ("any_l2_scan_cycles", "any_l2_scan_cycles"),
                          ("cycles_without_l2_scan", "cycles_without_l2_scan"), ("bank0_scan_starts", "bank0_scans")):
        assert sum(r[field] for r in rows) == case[metric], (count, policy, metric)
    return rows


def pair_windows(count, policy, rows):
    # Consecutive individual ACKs can bunch up. Use the ACK of the second tile
    # of each pair to mark progress under the same definition in all four arms.
    pairs = []
    for i in range(0, count, 2):
        a, b = rows[i:i+2]
        assert a["end"] == b["begin"]
        pairs.append(dict(tiles=count, policy=policy, window=f"to_ack_{i+1}",
                          begin=a["begin"], end=b["end"], cycles=a["cycles"]+b["cycles"],
                          any_l2_scan_cycles=a["any_l2_scan_cycles"]+b["any_l2_scan_cycles"],
                          cycles_without_l2_scan=a["cycles_without_l2_scan"]+b["cycles_without_l2_scan"],
                          bank0_scan_starts=a["bank0_scan_starts"]+b["bank0_scan_starts"]))
    pairs.append(rows[-1])
    assert sum(r["cycles"] for r in pairs) == rows[-1]["end"]
    return pairs


def main(out, four):
    small = verify_inputs(four)
    large = verify_inputs(out, "spatial_gemm_factor_eight")
    for p in POLICIES:
        for key in ("kernel_sha256", "observer_sha256", "config_sha256"):
            assert small[p][key] == large[p][key], (p, key)
    analyze_factorial(out, tile_count=8, output_hash=EIGHT_TILE_HASH, host_folder="spatial_gemm_factor_eight")
    lengths, comparisons, ack_rows, pair_rows = [], [], [], []
    for count, source in ((4, four), (8, out)):
        cases = {r["policy"]: {k: int(v) for k, v in r.items() if k != "policy"} for r in table(source/"summary.csv")}
        assert set(cases) == set(POLICIES)
        all_handoffs = table(source/"handoffs.csv")
        raw_effects = {r["metric"]: r for r in table(source/"factorial_effects.csv")}
        for p, case in cases.items():
            assert len({case[f"bank{i}_scans"] for i in range(4)}) == 1, (count, p)
            row = dict(tiles=count, policy=p)
            for metric in MEASURES:
                row[metric] = case[metric]
                row[metric+"_per_tile"] = case[metric]/count
            row["producer_wait_per_reuse"] = case["producer_wait_counter"]/(count-2)
            row["device_saving_pct_vs_ss"] = 100*(cases["ss"]["device_cycles"]-case["device_cycles"])/cases["ss"]["device_cycles"]
            lengths.append(row)
            handoffs = [r for r in all_handoffs if r["policy"] == p]
            assert len(handoffs) == count and [int(r["tile"]) for r in handoffs] == list(range(count))
            windows = ack_windows(source, count, p, case, handoffs)
            ack_rows.extend(windows)
            pair_rows.extend(pair_windows(count, p, windows))
        for metric in MEASURES:
            e = effects(metric, cases)
            row = dict(tiles=count, metric=metric)
            for contrast in CONTRASTS:
                assert e[contrast] == int(raw_effects[metric][contrast])
                row[contrast] = e[contrast]
                row[contrast+"_per_tile"] = e[contrast]/count
            row["combined_saving_pct_vs_ss"] = 100*e["observed_combined_saving"]/e["ss"]
            comparisons.append(row)
    write(out/"length_comparison.csv", lengths)
    write(out/"length_effects.csv", comparisons)
    write(out/"ack_intervals.csv", ack_rows)
    write(out/"pair_intervals.csv", pair_rows)
    print("Verified scan cycles and duration in every ACK interval, including the final drain, at both lengths.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", nargs="?", type=Path, default=HERE/"results")
    parser.add_argument("--four", type=Path, default=HERE.parent/"factorial_queue/results")
    args = parser.parse_args()
    main(args.out, args.four)
