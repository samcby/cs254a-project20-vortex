"""Split the observed cycle differences before and after the first ready publication."""
import argparse
import csv
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "gemm_trace"))
from rtl_fence_decode import ticks, write


def summarize(out, layout):
    with (out / "summary.csv").open(newline="") as stream:
        cases = list(csv.DictReader(stream))
    rows = {}
    initial_events = {}
    for case in cases:
        policy = case["policy"]
        begin, end = int(case["launch_edge"]), int(case["idle_edge"])
        ready = begin + int(case["first_ready_publish"])
        banks = [[] for _ in range(4)]
        initial_events[policy] = []
        for line in (out / f"rtl_{policy}.log").read_text().splitlines():
            if line.startswith(("SCAN ", "FENCE ", "ACTIVE ", "L2_AMO ")):
                timestamp = int(line.split()[1].removeprefix("cycle="))
                if begin <= timestamp <= ready:
                    initial_events[policy].append(line)
            if line.startswith("SCAN "):
                cycle, bank, state = map(int, line.split()[1:])
                banks[bank].append((cycle, state))
        scan = set.union(*(ticks(b, 3, begin, end) for b in banks))
        assert len(scan) == int(case["any_l2_scan_cycles"])
        before = sum(t < ready for t in scan)
        rows[policy] = dict(pre_ready_cycles=ready-begin, post_ready_cycles=end-ready,
                            pre_ready_scan=before, post_ready_scan=len(scan)-before,
                            device_cycles=end-begin, scan_cycles=len(scan),
                            producer_wait=int(case["producer_wait_counter"]), first_ack=int(case["first_ack"]))
    single, pair = rows["single_ack"], rows["pair_ack"]
    if layout == "matched_layout":
        assert initial_events["single_ack"] and initial_events["single_ack"] == initial_events["pair_ack"]
        print(f"Matched {len(initial_events['single_ack'])} initial hardware events through the first ready.")
    delta = {k: pair[k]-single[k] for k in single}
    assert delta["pre_ready_cycles"] + delta["post_ready_cycles"] == delta["device_cycles"]
    assert delta["pre_ready_scan"] + delta["post_ready_scan"] == delta["scan_cycles"]
    return [dict(layout=layout, policy=key, **r) for key, r in (*rows.items(), ("pair_minus_single", delta))]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("layout_out", type=Path)
    args = p.parse_args()
    rows = summarize(args.out, "separate_builds") + summarize(args.layout_out, "matched_layout")
    write(args.out / "layout_comparison.csv", rows)
