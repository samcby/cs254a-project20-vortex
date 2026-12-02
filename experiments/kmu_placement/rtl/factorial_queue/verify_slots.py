"""Check instruction-level queue reuse and the two production-side wait counters for all four policies."""
import argparse
import csv
import gzip
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from batched_ack.core_trace import write_instructions
from batched_ack.verify_reuse import inspect, write_rows
from batched_publish.slot_reuse import fields


def consumer_polls(out, policy, tiles):
    """Measure how long the consumer is already asking L2 for each ready flag."""
    with gzip.open(out / f"core_{policy}.log.gz", "rt") as f:
        events = [{k: int(v, 0) for k, v in fields(line).items()}
                  for line in f if line.startswith("L2_AMO ")]
    ready = {e["new"]: e for e in events if e["op"] == 3 and e["port"] == 0}
    launch = ready[1]["cycle"] - int(tiles[0]["ready_publish"])
    seq, count = 1, 0
    rows = []
    for e in events:
        if e["op"] != 2 or e["port"] != 2:
            continue
        assert e["addr"] == ready[seq]["addr"] and e["old"] == e["new"]
        t = e["cycle"] - launch
        if count == 0:
            first = t
        count += 1
        if e["old"] == seq:
            assert t == int(tiles[seq-1]["ready_read"])
            publication = ready[seq]["cycle"] - launch
            rows.append(dict(policy=policy, tile=seq-1, first_l2_poll=first, ready_publish=publication,
                             successful_l2_poll=t, polls=count, l2_poll_span=t-first,
                             waiting_before_publish=max(0, publication-first)))
            seq, count = seq+1, 0
    assert seq == len(tiles)+1 and count == 0
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--tiles", type=int, default=4)
    p.add_argument("--dump", type=Path, help="extract the common instruction table from a built kernel.dump and exit")
    args = p.parse_args()
    out = args.out
    instructions = out / "core_instructions.csv"
    if args.dump:
        out.mkdir(parents=True, exist_ok=True)
        write_instructions(args.dump, instructions)
        return
    with (out / "handoffs.csv").open(newline="") as f:
        handoffs = list(csv.DictReader(f))
    lifetimes, waits, address_patterns, consumer = [], [], [], []
    for policy in ("ss", "sp", "ps", "pp"):
        tiles = {int(row["tile"]): row for row in handoffs if row["policy"] == policy}
        assert set(tiles) == set(range(args.tiles))
        stores, offsets, windows = inspect(out, policy, out / f"core_{policy}.log.gz", tiles,
                                          paired_publish=policy[0] == "p", paired_ack=policy[1] == "p",
                                          instructions=instructions)
        lifetimes.extend(stores)
        waits.extend(windows)
        address_patterns.append(offsets)
        consumer.extend(consumer_polls(out, policy, tiles))
    assert all(offsets == address_patterns[0] for offsets in address_patterns[1:])
    write_rows(out / "slot_lifetimes.csv", lifetimes)
    write_rows(out / "core_ack_waits.csv", waits)
    write_rows(out / "consumer_ready_polls.csv", consumer)
    print(f"Verified {len(lifetimes)} tile lifetimes across four policies, including all {len(waits)} reuse waits.")
    print(f"Matched {sum(row['store_instructions'] for row in lifetimes)} SIMD stores and "
          f"{sum(row['consumer_load_instructions'] for row in lifetimes)} SIMD loads.")


if __name__ == "__main__":
    main()
