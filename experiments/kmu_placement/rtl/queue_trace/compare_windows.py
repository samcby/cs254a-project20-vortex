"""Count non-overlapping intervals of the two cores' fence locks and the shared L2 scans."""
import argparse
import csv
import gzip
import re
from pathlib import Path


def transitions_to_ticks(changes, lo, hi, wanted):
    """Signals are sampled just after an edge. A new state covers [edge, next edge)."""
    ticks = set()
    for (start, state), (stop, _) in zip(changes, changes[1:] + [(hi, None)]):
        if state == wanted:
            ticks.update(range(max(start, lo), min(stop, hi)))
    return ticks


def fields(line):
    return dict(part.split("=", 1) for part in line.split()[1:])


def rtl_inputs(out):
    with gzip.open(out / "rtl_core.log.gz", "rt") as trace:
        core_records = list(trace)
    atomics = [fields(line) for line in core_records if line.startswith("L2_AMO ")]
    keys = ("cycle", "bank", "op", "rhs")
    expected = [tuple(int(row[k], 0) for k in keys) for row in atomics]
    locks = [[], []]
    states = [[], [], [], []]
    observed = []
    for line in (out / "rtl_flush.log").read_text().splitlines():
        tokens = line.split()
        if tokens[:1] == ["ATOMIC"]:
            observed.append(tuple(map(int, tokens[1:])))
        elif tokens[:1] in (["FENCE"], ["SCAN"]):
            cycle, index, value = map(int, tokens[1:])
            (locks if tokens[0] == "FENCE" else states)[index].append((cycle, value))
    # Match every serialization point before combining clocks from two replays.
    assert expected and expected == observed
    samples = {}
    for line in core_records:
        if not line.startswith("CORE event=commit "):
            continue
        event = fields(line)
        if event["core"] == "1" and event["pc"] in ("80000640", "80000664") and int(event["mask"], 16) & 1:
            assert event["pc"] not in samples and event["wb"] == "1"
            samples[event["pc"]] = int(event["cycle"]), int(event["lane0"])
    lo, low_value = samples["80000640"]
    hi, high_value = samples["80000664"]
    assert high_value - low_value == hi - lo == 48100
    return lo, hi, locks, states


def simx_inputs(out):
    locks = [[], []]
    samples = {}
    scan_ticks = set()
    for line in (out / "simx_events.log").read_text().splitlines():
        e = line.split()
        if e[:2] == ["Q", "FENCE"]:
            cycle, core, block, value, _pc = map(int, e[2:])
            assert block == 0
            locks[core].append((cycle, value))
        elif e[:2] == ["Q", "CYCLE"]:
            cycle, core, _uuid, pc, value = map(int, e[2:])
            if core == 1 and pc in (0x80000640, 0x80000664):
                assert pc not in samples and cycle == value
                samples[pc] = cycle
        elif e[:2] == ["Q", "SCAN"]:
            scan_ticks.add(int(e[2]))
    lo, hi = samples[0x80000640], samples[0x80000664]
    assert hi - lo == 5452
    return lo, hi, locks, scan_ticks


def summarize(backend, lo, hi, locks, scanning):
    active = [transitions_to_ticks(history, lo, hi, 1) for history in locks]
    locked = active[0] | active[1]
    window = set(range(lo, hi))
    scanning &= window
    row = dict(backend=backend, begin=lo, end=hi, cycles=hi-lo,
               producer_fence=len(active[0]), consumer_fence=len(active[1]),
               simultaneous_fences=len(active[0] & active[1]), either_fence=len(locked),
               scanning_and_locked=len(scanning & locked), locked_without_scan=len(locked - scanning),
               scanning_without_lock=len(scanning - locked), neither=len(window - (scanning | locked)))
    assert sum(row[k] for k in ("scanning_and_locked", "locked_without_scan", "scanning_without_lock", "neither")) == hi-lo
    return row


def round_events(out, rtl_locks, simx_locks):
    def read_csv(name):
        with (out / name).open(newline="") as stream:
            return list(csv.DictReader(stream))

    # Retry loops use the same PC for each load. Match every AMOADD by its
    # in-warp order and its actual return before selecting the successful polls.
    retires = {}
    for line in (out / "simx_events.log").read_text().splitlines():
        e = line.split()
        if e[:2] == ["Q", "RETIRE"]:
            cycle, core, _uuid, pc = map(int, e[2:])
            retires.setdefault((core, pc), []).append(cycle)
    simx_retire = {}
    transactions = read_csv("simx_transactions.csv")
    for core, pc in ((1, 0x80000324), (0, 0x800004e8)):
        txns = [t for t in transactions if int(t["core"]) == core and int(t["pc"], 16) == pc]
        completions = retires[(core, pc)]
        assert len(txns) == len(completions)
        for i, (txn, complete) in enumerate(zip(txns, completions)):
            assert int(txn["returned"]) <= complete and (i == len(txns)-1 or complete < int(txns[i+1]["issue"]))
            simx_retire[txn["issue"]] = complete
    measurements = []
    for rtl, simx in zip(read_csv("rtl_core_rounds.csv"), read_csv("simx_rounds.csv"), strict=True):
        seq, slot = int(rtl["seq"]), int(rtl["slot"])
        assert (seq, slot) == (int(simx["seq"]), int(simx["slot"]))
        entries = [
            ("RTL", rtl_locks, rtl["ready_lsu"], rtl["ready_l2"], rtl["ready_read_lsu"], rtl["ready_read_l2"],
             rtl["ready_read_core"], rtl["ack_lsu"], rtl["ack_l2"], rtl["ack_read_core"]),
            ("SimX", simx_locks, simx["ready_issue"], simx["ready_commit"], simx["ready_poll_issue"],
             simx["ready_poll_commit"], simx_retire[simx["ready_poll_issue"]], simx["ack_issue"],
             simx["ack_commit"], simx_retire.get(simx["ack_poll_issue"], ""))]
        for backend, locks, issue, commit, poll, seen, got, ack, ack_commit, consumed in entries:
            issue, commit, poll, seen, got, ack, ack_commit = map(int, (issue, commit, poll, seen, got, ack, ack_commit))
            assert issue <= commit <= seen <= got <= ack <= ack_commit and poll <= seen
            assert (seq <= 2 and int(consumed) >= ack_commit) or (seq > 2 and consumed == "")
            measurements.append(dict(backend=backend, round=seq, slot=slot, ready_lsu=issue, ready_l2=commit,
                                     successful_poll_lsu=poll, successful_poll_l2=seen, consumer_core=got,
                                     ack_lsu=ack, ack_l2=ack_commit, producer_ack_core=consumed,
                                     consumer_after_ready=ack-got,
                                     consumer_fence_after_ready=len(transitions_to_ticks(locks[1], got, ack, 1))))
    assert len(measurements) == 8
    with (out / "round_comparison.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=measurements[0])
        writer.writeheader()
        writer.writerows(measurements)


def main(out):
    lo, hi, rtl_locks, banks = rtl_inputs(out)
    scans = set().union(*(transitions_to_ticks(changes, lo, hi, 3) for changes in banks))
    rtl = summarize("RTL", lo, hi, rtl_locks, scans)
    lo, hi, simx_locks, scans = simx_inputs(out)
    simx = summarize("SimX", lo, hi, simx_locks, scans)
    round_events(out, rtl_locks, simx_locks)
    for backend, reference, log in (("RTL", "rtlsim", "rtl_flush.log"), ("SimX", "simx", "simx_host.log")):
        archived = Path(__file__).resolve().parent.parent / "results/queue_control" / f"{reference}_four_w0.log"
        expected = re.search(r"^WARP .+$", archived.read_text(), re.M)[0]
        assert expected in (out / log).read_text(), backend
    with (out / "fence_window.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rtl.keys())
        writer.writeheader()
        writer.writerows((simx, rtl))
    print(simx)
    print(rtl)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    main(p.parse_args().out.resolve())
