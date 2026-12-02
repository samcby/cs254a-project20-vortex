"""Match RTL queue generations, consumer instruction completions and producer tensor work."""
import argparse
from collections import defaultdict, deque
import csv
import gzip
from pathlib import Path


AMO_PC = {
    0x800009dc: "ready_write", 0x800004d4: "ready_read",
    0x8000067c: "ack_write", 0x80000910: "ack_read",
}
RELU_PC = {0x80000570, 0x800005cc, 0x800005f4, 0x80000618, 0x80000644}


def kv(line):
    return dict(item.split("=", 1) for item in line.split()[1:])


def write_rows(path, rows):
    with path.open("w", newline="") as stream:
        w = csv.DictWriter(stream, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def read_core(out):
    pending, commits, cache = [], defaultdict(deque), defaultdict(deque)
    fmax, anchors = [], []
    with gzip.open(out / "rtl_core_split.log.gz", "rt") as log:
        for line in log:
            if line.startswith("CORE "):
                e = kv(line)
                pc, core, tick = int(e["pc"], 16), int(e["core"]), int(e["cycle"])
                if pc in AMO_PC:
                    if e["event"] == "lsu":
                        pending.append((core, pc, tick, int(e["addr"], 16), int(e["rhs"])))
                    else:
                        commits[core, pc].append((tick, int(e["lane0"]), int(e["mask"], 16)))
                if e["event"] == "commit" and core == 1 and pc in RELU_PC:
                    fmax.append((tick, int(e["mask"], 16).bit_count()))
            elif line.startswith("L2_AMO "):
                anchors.append(line.strip())
                e = {k: int(v, 0) for k, v in kv(line).items()}
                assert e["port"] in (0, 2)
                cache[e["port"] // 2, e["op"], e["addr"]].append(e)
    events, generations = [], defaultdict(dict)
    targets = {"ready_read": 1, "ack_read": 1}
    for core, pc, issue, addr, rhs in pending:
        name = AMO_PC[pc]
        read = name.endswith("_read")
        atomic = cache[core, 2 if read else 3, addr].popleft()
        retired, value, mask = commits[core, pc].popleft()
        assert issue <= atomic["cycle"] < retired and mask & 1 and rhs == atomic["rhs"]
        seq = targets[name] if read else rhs
        if read:
            assert value == atomic["old"] == atomic["new"]
        else:
            assert atomic["new"] == seq and 1 <= seq <= 4
        success = not read or value == seq
        event = dict(sequence=seq, action=name, core=core, address=hex(addr), old=atomic["old"],
                     value=atomic["new"], issue=issue, l2=atomic["cycle"], retire=retired, success=int(success))
        events.append(event)
        if success:
            assert name not in generations[seq]
            generations[seq][name] = event
            if read:
                targets[name] += 1
    assert not any(commits.values()) and not any(cache.values())
    assert targets == {"ready_read": 5, "ack_read": 3}
    assert set(generations) == {1, 2, 3, 4}
    write_rows(out / "rtl_queue_transactions.csv", events)
    return generations, fmax, anchors


def read_tensor(out, anchors):
    lines = (out / "rtl_tcu_split.log").read_text().splitlines()
    assert [line for line in lines if line.startswith("L2_AMO ")] == anchors
    issues = defaultdict(list)
    live = set()
    for line in lines:
        if line.startswith("TCU "):
            _, cycle, core, packed = line.split()
            assert int(core) == 0
            cycle, packed = int(cycle), int(packed, 16)
            live.add(cycle)
            for block in range(4):
                if packed & (16 << (5 * block)):
                    issues[block].append(cycle)
    assert all(len(issues[b]) == 128 for b in range(4))
    # Each block accepts 32 K=16 arithmetic micro-ops per tile. After an
    # acceptance the real FEDP valid bit crosses five consecutive stages.
    active, accepts = {}, {}
    for tile in range(1, 5):
        accepts[tile] = [c for b in range(4) for c in issues[b][32*(tile-1):32*tile]]
        active[tile] = {c+d for c in accepts[tile] for d in range(5)}
    assert set.union(*active.values()) == live
    return active, accepts


def read_fences(out, anchors):
    lines = (out / "rtl_fence_split.log").read_text().splitlines()
    assert [line for line in lines if line.startswith("L2_AMO ")] == anchors
    end, = [int(line.split()[1]) for line in lines if line.startswith("RUN_END ")]
    changes = defaultdict(list)
    for line in lines:
        parts = line.split()
        if parts[:1] in (["FENCE"], ["SCAN"]):
            tick, index, value = map(int, parts[1:])
            changes[parts[0], index].append((tick, value))

    def ticks(label, index, state):
        steps = changes[label, index]
        return {t for (a, v), (b, _) in zip(steps, steps[1:] + [(end, 0)]) if v == state
                for t in range(a, min(b, end))}

    return ticks("FENCE", 0, 1), ticks("FENCE", 1, 1), set.union(*(ticks("SCAN", b, 3) for b in range(4)))


def main(out):
    for mode in ("fused", "split"):
        trace_host = (out / f"rtl_core_{mode}_host.log").read_text()
        baseline_label = "fused" if mode == "fused" else "forward"
        baseline = (Path(__file__).resolve().parent.parent / "system-results" /
                    f"rtlsim_dpi_{baseline_label}.log").read_text()
        def checked_lines(s):
            return [line for line in s.splitlines() if line.startswith(("PLACEMENT ", "STAGES ", "RESULT ", "PASSED!"))]
        assert trace_host.rstrip().endswith("PASSED!") and checked_lines(baseline) == checked_lines(trace_host)
    generations, fmax, anchors = read_core(out)
    tensor, accepts = read_tensor(out, anchors)
    prod_lock, cons_lock, scan = read_fences(out, anchors)
    rows, overlap = [], []
    for seq in range(1, 5):
        g = generations[seq]
        ready, seen, ack = g["ready_write"], g["ready_read"], g["ack_write"]
        assert ready["address"] == seen["address"]
        if seq <= 2:
            assert ack["address"] == g["ack_read"]["address"]
        begin, end = seen["retire"], ack["issue"]
        assert ready["l2"] <= seen["l2"] < begin < end
        window = set(range(begin, end))
        l2_window = set(range(seen["l2"], ack["l2"]))
        next_valid = tensor.get(seq+1, set())
        any_valid = set.union(*tensor.values())
        relu = [(t, n) for t, n in fmax if begin <= t < end]
        assert sum(n for _, n in relu) == 2048
        rows.append(dict(tile=seq-1, sequence=seq, slot=(seq-1) % 2, ready_issue=ready["issue"], ready_l2=ready["l2"],
                         ready_poll_l2=seen["l2"], ready_read_core=begin, first_relu=relu[0][0], last_relu=relu[-1][0],
                         ack_issue=end, ack_l2=ack["l2"], ack_read_core=g.get("ack_read", {}).get("retire",""),
                         consumer_window=end-begin, relu_elements=sum(n for _, n in relu),
                         consumer_fence=len(window & cons_lock), producer_fence=len(window & prod_lock),
                         l2_scan=len(window & scan), any_tensor_valid=len(window & any_valid),
                         next_tensor_accepts=sum(t in window for t in accepts.get(seq+1, [])),
                         next_tensor_valid=len(window & next_valid),
                         next_valid_during_consumer_fence=len(window & next_valid & cons_lock),
                         next_valid_during_l2_scan=len(window & next_valid & scan)))
        for gen, accept in accepts.items():
            overlap.append(dict(gemm_tile=gen-1, relu_tile=seq-1,
                                core_window_uops=sum(t in window for t in accept),
                                core_window_issue_cycles=len(window & set(accept)),
                                core_window_fedp_valid=len(window & tensor[gen]),
                                consumer_fence_and_valid=len(window & cons_lock & tensor[gen]),
                                scan_and_valid=len(window & scan & tensor[gen]),
                                l2_window_uops=sum(t in l2_window for t in accept),
                                l2_window_issue_cycles=len(l2_window & set(accept)),
                                l2_window_fedp_valid=len(l2_window & tensor[gen])))
    assert sum(r["relu_elements"] for r in rows) == sum(n for _, n in fmax) == 8192
    write_rows(out / "rtl_tile_handoffs.csv", rows)
    write_rows(out / "rtl_mapping_overlap.csv", overlap)
    print(f"Verified {len(anchors)} matching L2 transactions in three replays, four queue generations and 8,192 ReLU elements.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    main(p.parse_args().out)
