"""Match each flag instruction to its L2 update and core completion in the same run."""
import csv
import gzip
from collections import defaultdict, deque
from pathlib import Path


ROOT = Path(__file__).resolve().parent / "results"
PC = {0x80000094: "start_poll", 0x800001F8: "start_publish",
      0x80000324: "ready_poll", 0x8000045C: "ack_publish",
      0x800004E8: "ack_poll", 0x800005D8: "ready_publish"}


def save_csv(name, rows):
    with (ROOT / name).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def main():
    with gzip.open(ROOT / "rtl_core.log.gz", "rt") as stream:
        lines = stream.read().splitlines()
    lsu = []
    commit = defaultdict(deque)
    cache = defaultdict(deque)
    stats = {}
    fences = defaultdict(list)
    consumer_retire = []
    consumer_lsu = defaultdict(list)
    for line in lines:
        if line.startswith("CORE "):
            data = dict(field.split("=") for field in line.split()[1:])
            pc, core, cycle = int(data["pc"], 16), int(data["core"]), int(data["cycle"])
            if core == 1 and data["event"] == "commit":
                consumer_retire.append((cycle, pc))
            elif core == 1:
                consumer_lsu[pc].append(cycle)
            if pc in PC:
                if data["event"] == "lsu":
                    lsu.append((pc, core, cycle, int(data["addr"], 16), int(data["rhs"])))
                else:
                    commit[(core, pc)].append((cycle, int(data["lane0"]), int(data["mask"], 16)))
            elif core == 1 and data["event"] == "commit" and pc in (0x80000628, 0x80000640, 0x80000664):
                assert pc not in stats
                stats[pc] = (cycle, int(data["lane0"]))
            elif pc in (0x800003A4, 0x80000434, 0x800005B0):
                fences[(core, pc, data["event"])].append(cycle)
        elif line.startswith("L2_AMO "):
            q = {key: int(value, 0) for key, value in (field.split("=") for field in line.split()[1:])}
            assert q["port"] in (0, 2)
            cache[(q["port"] // 2, q["addr"], q["op"])].append(q)
    rows, rounds = [], defaultdict(dict)
    next_target = defaultdict(lambda: 1)
    for pc, core, issue, addr, rhs in lsu:
        name = PC[pc]
        is_poll = name.endswith("poll")
        q = cache[(core, addr, 2 if is_poll else 3)].popleft()
        end, value, mask = commit[(core, pc)].popleft()
        assert mask & 1 and issue <= q["cycle"] < end and rhs == q["rhs"]
        if is_poll:
            assert q["old"] == q["new"] == value and rhs == 0
            target = next_target[name]
            success = (value == target)
            next_target[name] += int(success)
        else:
            assert q["new"] == rhs
            target, success = rhs, True
        row = dict(action=name, target=target, core=core, pc=f"{pc:08x}", flag=f"{addr:08x}",
                   lsu_accept=issue, l2_update=q["cycle"], core_commit=end, old=q["old"],
                   new=q["new"], success=int(success))
        rows.append(row)
        if success and not name.startswith("start"):
            assert name not in rounds[target]
            rounds[target][name] = row
    assert all(not pending for pending in list(commit.values()) + list(cache.values()))
    assert sorted(rounds) == [1, 2, 3, 4] and next_target == {"start_poll": 2, "ready_poll": 5, "ack_poll": 3}
    result = []
    for n in range(1, 5):
        r = rounds[n]
        publish, read, ack = r["ready_publish"], r["ready_poll"], r["ack_publish"]
        result.append(dict(seq=n, slot=(n-1) % 2, ready_lsu=publish["lsu_accept"],
                           ready_l2=publish["l2_update"], ready_read_lsu=read["lsu_accept"],
                           ready_read_l2=read["l2_update"], ready_read_core=read["core_commit"],
                           consumer_acquire_fence_lsu=fences[1,0x800003A4,"lsu"][n-1],
                           consumer_release_fence_lsu=fences[1,0x80000434,"lsu"][n-1],
                           ack_lsu=ack["lsu_accept"], ack_l2=ack["l2_update"],
                           ack_read_l2=r.get("ack_poll", {}).get("l2_update", ""),
                           ack_read_core=r.get("ack_poll", {}).get("core_commit", "")))
    csr = [dict(consumer_marker=name, pc=f"{pc:08x}", global_commit_cycle=stats[pc][0],
                mcycle_low=stats[pc][1]) for name, pc in [("first", 0x80000628), ("span_start", 0x80000640),
                                                          ("span_end", 0x80000664)]]
    assert csr[-1]["mcycle_low"] - csr[-2]["mcycle_low"] == 48100
    assert csr[-1]["global_commit_cycle"] - csr[-2]["global_commit_cycle"] == 48100
    start, end = csr[-2]["global_commit_cycle"], csr[-1]["global_commit_cycle"]
    retired = [(cyc, pc) for cyc, pc in consumer_retire if start <= cyc <= end]
    gaps = []
    for (before, prev_pc), (after, pc) in zip(retired, retired[1:]):
        if after - before > 1000:
            issue, = [t for t in consumer_lsu[pc] if before - 100 < t < after]
            gaps.append(dict(prev_commit=before, prev_pc=f"{prev_pc:08x}", next_commit=after,
                             next_pc=f"{pc:08x}", commit_gap=after-before, lsu_accept=issue,
                             lsu_to_commit=after-issue))
    save_csv("rtl_core_long_gaps.csv", gaps)
    save_csv("rtl_core_amos.csv", rows)
    save_csv("rtl_core_rounds.csv", result)
    save_csv("rtl_core_mcycle.csv", csr)
    print(f"{len(rows)} flag instructions matched from LSU acceptance to L2 to core completion")
    for row in result:
        print(*row.values(), sep=",")


if __name__ == "__main__":
    main()
