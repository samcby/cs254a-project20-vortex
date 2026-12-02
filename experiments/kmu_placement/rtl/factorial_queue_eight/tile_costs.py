"""Check each slot generation against CPU values and join waits to the ACK progress windows."""
import argparse
from collections import Counter
import csv
import gzip
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from batched_publish.slot_reuse import DATA_OFFSET, TILE_BYTES, fields
from factorial_queue_eight.verify_simx import reference_bits
from gemm_trace.core_overlap import write_rows

POLICIES = ("ss", "sp", "ps", "pp")


def read(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def reference(tiles):
    assert tiles in (4, 8)
    return reference_bits()[:tiles*2048]


def verify_values(out, policy, lives, raw):
    """Use actual LSU store operands and consumer register writebacks, including overwritten generations."""
    slot_rows = [[r for r in lives if int(r["slot"]) == slot] for slot in (0, 1)]
    log = out/f"core_{policy}.log.gz"
    with gzip.open(log, "rt") as f:
        first_ready = next(fields(s) for s in f if s.startswith("L2_AMO ") and " port=0 " in s and " op=3 " in s)
    queue = int(first_ready["addr"], 16)
    launch = int(first_ready["cycle"])-int(lives[0]["ready_publish"])
    pending = {}
    checked = Counter()
    with gzip.open(log, "rt") as f:
        for line in f:
            if not line.startswith("CORE "):
                continue
            e = fields(line)
            t, pc, core = int(e["cycle"])-launch, e["pc"], int(e["core"])
            if e["event"] == "commit":
                if core == 1 and pc in pending:
                    tile, issue, ack, expected = pending.pop(pc)
                    assert issue < t < ack and e["wb"] == "1", (policy, tile, t, e)
                    checked[tile, "load"] += 1
                    # The observer records the last retirement packet. Its lane-0
                    # data is meaningful only when lane 0 is active in that packet.
                    if int(e["mask"], 16) & 1:
                        assert int(e["lane0"]) == expected, (policy, tile, t, e)
                        checked[tile, "load_value"] += 1
                continue
            relative = int(e["addr"], 16)-queue-DATA_OFFSET
            if not 0 <= relative < 2*TILE_BYTES:
                continue
            slot, offset = divmod(relative, TILE_BYTES)
            bounds = ("first_store", "last_store") if core == 0 else ("first_payload_load", "last_payload_load")
            generation, = [r for r in slot_rows[slot] if int(r[bounds[0]]) <= t <= int(r[bounds[1]])]
            tile = int(generation["tile"])
            row, col = divmod(offset//4, 32)
            expected = raw[(tile//4*64+row)*128 + tile%4*32+col]
            if core == 0:
                assert int(e["rhs"]) == expected, (policy, tile, offset, t, e)
                checked[tile, "store"] += 1
            else:
                assert pc not in pending, (policy, pc, t)
                pending[pc] = tile, t, int(generation["consumer_ack"]), expected
    assert not pending
    assert all(checked[t, op] == 64 for t in range(len(lives)) for op in ("load", "store"))
    assert all(checked[t, "load_value"] > 0 for t in range(len(lives)))
    return checked


def main(out, four):
    windows = read(out/"ack_intervals.csv")
    rows = []
    for count, source in ((4, four), (8, out)):
        raw = reference(count)
        lifetimes, waits = read(source/"slot_lifetimes.csv"), read(source/"core_ack_waits.csv")
        totals = {r["policy"]: r for r in read(source/"summary.csv")}
        for p in POLICIES:
            lives = [r for r in lifetimes if r["policy"] == p]
            assert [int(r["tile"]) for r in lives] == list(range(count))
            checked = verify_values(source, p, lives, raw)
            tile_waits = {int(r["reuse_tile"]): int(r["wait_mcycle"]) for r in waits if r["policy"] == p}
            assert set(tile_waits) == set(range(2, count))
            assert sum(tile_waits.values()) == int(totals[p]["producer_wait_counter"])
            phases = [r for r in windows if int(r["tiles"]) == count and r["policy"] == p]
            assert [r["window"] for r in phases] == [f"to_ack_{t}" for t in range(count)] + ["drain"]
            for t, phase in enumerate(phases):
                drain = t == count
                rows.append(dict(tiles=count, policy=p, tile="drain" if drain else t, slot="" if drain else t%2,
                                 begin=phase["begin"], end=phase["end"], elapsed=phase["cycles"],
                                 any_l2_scan=phase["any_l2_scan_cycles"], bank0_scan_starts=phase["bank0_scan_starts"],
                                 producer_wait_for_tile="" if drain else tile_waits.get(t,0),
                                 lane0_stores_checked="" if drain else checked[t,"store"],
                                 load_commits="" if drain else checked[t,"load"],
                                 active_lane0_load_values_checked="" if drain else checked[t,"load_value"]))
    write_rows(out/"per_tile.csv", rows)
    print("Verified each generation's 64 lane-0 store values, 64 load retirements and each active lane-0 writeback.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", nargs="?", type=Path, default=HERE/"results")
    p.add_argument("--four", type=Path, default=HERE.parent/"factorial_queue/results")
    args = p.parse_args()
    main(args.out, args.four)
