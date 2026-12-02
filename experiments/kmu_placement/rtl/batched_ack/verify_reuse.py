"""Measure both producer wait_seq calls and check slot lifetime against the consumer's RTL loads."""
import argparse
from collections import defaultdict
import csv
import gzip
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from batched_publish.slot_reuse import check_policy, fields, DATA_OFFSET, TILE_BYTES
from gemm_trace.core_overlap import write_rows


def inspect(out, policy, trace, times, *, paired_publish=True, paired_ack=None, instructions=None):
    if paired_ack is None:
        paired_ack = policy == "pair_ack"
    with (instructions or out / f"ops_{policy}.csv").open(newline="") as f:
        ops = {r["pc"]: r["mnemonic"] for r in csv.DictReader(f)}
    tile_count = len(times)
    assert set(times) == set(range(tile_count))
    stores, offsets = check_policy(out, policy, trace, {pc for pc, ins in ops.items() if ins == "fsw"}, tile_count)
    with gzip.open(trace, "rt") as f:
        raw = f.read().splitlines()
    atoms = [{k: int(v, 0) for k, v in fields(s).items()} for s in raw if s.startswith("L2_AMO ")]
    ready0, = [a for a in atoms if a["op"] == 3 and a["port"] == 0 and a["new"] == 1]
    launch = ready0["cycle"] - stores[0]["ready_publish"]
    queue = ready0["addr"]
    polls = []
    loads = [[], []]
    commits = defaultdict(list)
    for line in raw:
        if not line.startswith("CORE "):
            continue
        e = fields(line)
        pc, core = e["pc"], int(e["core"])
        t = int(e["cycle"]) - launch
        if e["event"] == "commit":
            if int(e["mask"], 16) & 1 and pc in ops:
                commits[core, pc].append((t, int(e["lane0"]), int(e["mask"], 16)))
            continue
        address = int(e["addr"], 16)
        if core == 0 and address in (queue + 256, queue + 384):
            assert ops[pc] == "amoadd.w.aqrl"
            polls.append((t, pc, address))
        if core == 1 and queue+DATA_OFFSET <= address < queue+DATA_OFFSET+2*TILE_BYTES:
            slot, offset = divmod(address-queue-DATA_OFFSET, TILE_BYTES)
            assert ops[pc] == "flw"
            loads[slot].append((t, offset, pc))

    waits = []
    poll_pc, = {pc for t, pc, address in polls}
    csr = sorted(pc for pc, ins in ops.items() if ins == "csrr")
    before_pc = max(pc for pc in csr if pc < poll_pc)
    after_pc = min(pc for pc in csr if pc > poll_pc)
    before, after = commits[0, before_pc], commits[0, after_pc]
    assert len(before) == len(after) == tile_count-2
    l2_polls = [a for a in atoms if a["op"] == 2 and a["port"] == 0
                and a["addr"] in (queue + 256, queue + 384)]
    returns = commits[0, poll_pc]
    assert len(l2_polls) == len(polls) == len(returns)
    cursor = 0
    consumer_offsets = set(range(0, TILE_BYTES, 32*4))
    for tile in range(2, tile_count):
        slot, target = tile % 2, tile-1
        start, start_count, _ = before[tile-2]
        end, end_count, _ = after[tile-2]
        first = cursor
        while cursor < len(polls) and polls[cursor][0] <= end:
            issue, _, address = polls[cursor]
            a = l2_polls[cursor]
            retire, read_value, mask = returns[cursor]
            assert address == a["addr"] == queue+(2+slot)*128
            assert start <= issue <= a["cycle"]-launch < retire <= end and mask == 1
            assert read_value == a["old"] == a["new"] <= target and a["rhs"] == 0
            cursor += 1
        assert cursor > first and all(a["old"] < target for a in l2_polls[first:cursor-1])
        success = l2_polls[cursor-1]
        retire = returns[cursor-1][0]
        assert success["old"] == target and success["cycle"]-launch == stores[tile]["old_ack_read"]
        assert retire < stores[tile]["first_store"]
        waits.append(dict(policy=policy, slot=slot, reuse_tile=tile, first_lsu_poll=polls[first][0],
                          successful_poll_retire=retire, polls=cursor-first,
                          lsu_poll_to_success=retire-polls[first][0], wait_mcycle=end_count-start_count,
                          ack_to_first_store=stores[tile]["ack_to_first_store"]))
    assert cursor == len(polls)
    for tile, row in enumerate(stores):
        start, end = int(times[tile]["ready_read"]), int(times[tile]["ack_publish"])
        accesses = [x for x in loads[tile % 2] if start <= x[0] < end]
        assert len(accesses) == 64 and {offset for t, offset, pc in accesses} == consumer_offsets
        row.update(consumer_ready_read=start, first_payload_load=accesses[0][0], last_payload_load=accesses[-1][0],
                   consumer_load_instructions=len(accesses), consumer_ack=end)
    assert sum(map(len, loads)) == tile_count*64
    stages, = [fields(s) for s in raw if s.startswith("STAGES ")]
    assert sum(w["wait_mcycle"] for w in waits) == int(stages["wait0"])
    for first in range(0, tile_count-1, 2):
        if paired_publish:
            assert stores[first+1]["last_store"] < stores[first]["ready_publish"]
        if paired_ack:
            assert stores[first+1]["last_payload_load"] < stores[first]["consumer_ack"]
    return stores, offsets, waits


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--single-trace", type=Path, default=HERE.parent / "batched_publish/results/rtl_pair_core.log.gz")
    args = p.parse_args()
    with (args.out / "handoffs.csv").open(newline="") as f:
        times = list(csv.DictReader(f))
    writes, waits, patterns = [], [], []
    for policy, trace in (("single_ack", args.single_trace), ("pair_ack", args.out / "core_pair_ack.log.gz")):
        tiles = {int(r["tile"]): r for r in times if r["policy"] == policy}
        rows, offsets, windows = inspect(args.out, policy, trace, tiles)
        writes.extend(rows)
        waits.extend(windows)
        patterns.append(offsets)
    assert patterns[0] == patterns[1]
    write_rows(args.out / "slot_lifetimes.csv", writes)
    write_rows(args.out / "core_ack_waits.csv", waits)
    print("Verified both waits against kernel MCYCLE, and all 256 slot stores and 256 slot loads per policy.")


if __name__ == "__main__":
    main()
