"""Measure the register chains and retirement intervals of the executed FMA loop."""
import argparse
from collections import Counter, defaultdict
import csv
import gzip
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from batched_publish.slot_reuse import fields
from factorial_queue_eight.analyze import scan_spans
from gemm_trace.core_overlap import write_rows


def instructions(out):
    result = {}
    with gzip.open(out/"kernel.dump.gz", "rt") as stream:
        for line in stream:
            match = re.match(r"^\s*([a-f0-9]+):\s+([a-f0-9]{8})\s+(\S+)\s*(.*)$", line)
            if match:
                pc, word, mnemonic, operands = match.groups()
                result[int(pc, 16)] = int(word, 16), mnemonic, operands
    return result


def table_row(out, filename, mode, key="mapping"):
    with (out/filename).open(newline="") as stream:
        return [r for r in csv.DictReader(stream) if r[key] == mode]


def analyze(out, insns, mode, warps, elements):
    summary, = table_row(out, "summary.csv", mode)
    tiles = table_row(out, "tile_service.csv", mode)
    launch, idle = int(summary["launch_edge"]), int(summary["idle_edge"])
    raw = (out/f"rtl_{mode}.log").read_text().splitlines()
    scan, _ = scan_spans(raw, launch, idle)
    commits, loads_or_stores = Counter(), Counter()
    service_stack_requests = Counter()
    consumer_windows = [(launch+int(t["first_slot_load"]), launch+int(t["last_output_store"])+1) for t in tiles]
    by_slot = defaultdict(list)
    with gzip.open(out/f"core_{mode}.log.gz", "rt") as trace:
        for line in trace:
            if not line.startswith("CORE ") or " core=1 " not in line:
                continue
            e = fields(line)
            pc = int(e["pc"], 16)
            if e["event"] == "lsu":
                loads_or_stores[pc] += 1
                if pc in insns and "(sp)" in insns[pc][2]:
                    tick = int(e["cycle"])
                    if any(a <= tick < b for a,b in consumer_windows):
                        op = insns[pc][1]
                        assert op in ("lw","sw","flw","fsw")
                        service_stack_requests[op] += 1
            elif e["event"] == "commit":
                commits[pc] += 1
                if pc in insns and insns[pc][1] == "fmadd.s":
                    assert int(e["mask"], 16) == 0xffffffff and e["wb"] == "1"
                    by_slot[int(e["slot"])].append((int(e["cycle"]), pc))

    fma_pcs = sorted({pc for events in by_slot.values() for _, pc in events})
    assert len(fma_pcs) == elements and len(by_slot) == warps
    accumulators, coefficients = set(), set()
    for pc in fma_pcs:
        word = insns[pc][0]
        rd, rs1 = (word >> 7) & 31, (word >> 15) & 31
        assert rd == rs1 and (word & 0x7f) == 0x43
        accumulators.add(rd)
        coefficients.update(((word >> 20) & 31, (word >> 27) & 31))
    assert len(accumulators) == elements and accumulators.isdisjoint(coefficients)

    # Select the innermost backward branch enclosing all the executed FMA instructions.
    loops = []
    for pc, (_, op, operands) in insns.items():
        target = re.search(r"(?:^|,\s*)0x([a-f0-9]+)\s*<", operands)
        if op.startswith("b") and target:
            left = int(target.group(1), 16)
            if left <= fma_pcs[0] <= fma_pcs[-1] <= pc:
                loops.append((pc-left, left, pc))
    _, left, branch = min(loops)
    starts_to_ends = []
    group_size = 56*elements
    group_count = 0
    for events in by_slot.values():
        assert len(events) % group_size == 0
        for i in range(0, len(events), group_size):
            group = events[i:i+group_size]
            assert Counter(pc for _, pc in group) == dict.fromkeys(fma_pcs, 56)
            start, end = group[0][0], group[-1][0]+1
            assert sum(a <= start < end <= b for a,b in consumer_windows) == 1
            starts_to_ends.append((start, end))
            group_count += 1
    assert group_count*elements*32 == 16384 and commits[branch] == group_count*56
    # Average spacing on one active issue slot. Unlike the union below, this
    # denominator counts adjacent FMA pairs on different slots separately.
    gap_sum = sum(end-start-1 for start,end in starts_to_ends)
    gap_count = group_count*(group_size-1)
    merged = []
    for start, end in sorted(starts_to_ends):
        if merged and start <= merged[-1][1]:
            merged[-1] = merged[-1][0], max(end, merged[-1][1])
        else:
            merged.append((start, end))
    span = sum(end-start for start, end in merged)
    scan_in_groups = sum(max(0, min(end,b)-max(start,a)) for start,end in merged for a,b in scan)
    non_scan = span-scan_in_groups
    consumer = sum(int(t["consumer_window_non_scan"]) for t in tiles)
    assert consumer >= non_scan
    # Partition the gaps between payload windows by when the consumer first
    # read the expected ready sequence at L2. All intervals exclude the end edge.
    def unscanned(a, b):
        return b-a-sum(max(0, min(b,hi)-max(a,lo)) for lo,hi in scan)

    before_ready = after_ready = 0
    previous = launch
    handoffs = table_row(out, "handoffs.csv", mode, key="policy")
    assert len(handoffs) == len(consumer_windows)
    for tile, ((start,end), handoff) in enumerate(zip(consumer_windows, handoffs)):
        assert int(handoff["tile"]) == tile
        ready = launch + int(handoff["ready_read"])
        assert previous <= ready <= start
        before_ready += unscanned(previous, ready)
        after_ready += unscanned(ready, start)
        previous = end
    drain = unscanned(previous, idle)
    assert before_ready + after_ready + drain + consumer == int(summary["cycles_without_l2_scan"])
    warp_fmas = sum(commits[pc] for pc in fma_pcs)
    assert warp_fmas*32 == 917504
    return dict(mapping=mode, accumulator_registers=" ".join(f"f{r}" for r in sorted(accumulators)),
                inner_loop_pc=f"{left:08x}", back_branch_pc=f"{branch:08x}",
                warp_groups=group_count, warp_fma_commits=warp_fmas, back_branch_commits=commits[branch],
                inner_non_fma_commits=sum(n for pc,n in commits.items() if left<=pc<=branch and pc not in fma_pcs),
                inner_lsu_requests=sum(n for pc,n in loads_or_stores.items() if left<=pc<=branch),
                consumer_window_stack_loads=service_stack_requests["lw"]+service_stack_requests["flw"],
                consumer_window_stack_stores=service_stack_requests["sw"]+service_stack_requests["fsw"],
                mean_same_slot_fma_gap_in_group=round(gap_sum/gap_count, 3),
                group_span_union_cycles=span, group_span_scan_cycles=scan_in_groups,
                group_span_non_scan_cycles=non_scan, other_consumer_non_scan_cycles=consumer-non_scan,
                before_ready_read_non_scan=before_ready, ready_read_to_payload_non_scan=after_ready,
                drain_non_scan=drain)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path, nargs="?", default=HERE/"results")
    out = p.parse_args().out
    insns = instructions(out)
    rows = [analyze(out, insns, *case) for case in (("w2e4",2,4), ("w2e8",2,8), ("w4e4",4,4))]
    write_rows(out/"loop_activity.csv", rows)
