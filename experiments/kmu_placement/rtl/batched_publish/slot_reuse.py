"""Join LSU store handshakes with L2 ready/ack events for the two queue slots."""
import argparse
import csv
import gzip
from pathlib import Path

HERE = Path(__file__).resolve().parent
TILE_BYTES = 64 * 32 * 4
# TileQueue has two 128-byte ready flags, two ack flags and two stage records.
DATA_OFFSET = (2 + 2 + 2) * 128


def fields(line):
    return dict(word.split("=", 1) for word in line.split()[1:])


def check_policy(out, policy, path, store_pcs, tile_count=4):
    with gzip.open(path, "rt") as archive:
        core_log = archive.read().splitlines()
    fence_log = (out / f"rtl_{policy}.log").read_text().splitlines()
    assert core_log[-1] == fence_log[-1] == "PASSED!"
    for prefix in ("L2_AMO ", "RESULT ", "STAGES "):
        assert [s for s in core_log if s.startswith(prefix)] == [s for s in fence_log if s.startswith(prefix)]
    launch, = [int(s.split()[1]) for s in fence_log if s.startswith("RUN_BEGIN ")]
    atomics = [{k: int(v, 0) for k, v in fields(s).items()} for s in core_log if s.startswith("L2_AMO ")]
    publications = [a for a in atomics if a["op"] == 3 and a["port"] == 0]
    assert [a["new"] for a in publications] == list(range(1, tile_count+1))
    ready = {a["new"]: a for a in publications}
    base = ready[1]["addr"]
    payload = base + DATA_OFFSET
    stores = [[], []]
    for line in core_log:
        if not line.startswith("CORE event=lsu ") or " core=0 " not in line:
            continue
        event = fields(line)
        addr = int(event["addr"], 16)
        if payload <= addr < payload + 2 * TILE_BYTES:
            assert event["pc"] in store_pcs, (policy, event)
            slot, offset = divmod(addr - payload, TILE_BYTES)
            stores[slot].append((int(event["cycle"]), offset))

    rows, reference_offsets = [], None
    for tile in range(tile_count):
        slot, seq = tile % 2, tile + 1
        publish = ready[seq]["cycle"]
        assert ready[seq]["addr"] == base + 128 * slot
        previous = ready[seq - 2]["cycle"] if tile >= 2 else launch
        writes = [(t, offset) for t, offset in stores[slot] if previous < t < publish]
        offsets = sorted(offset for t, offset in writes)
        # The LSU sampler emits one instruction handshake and lane-0 address
        # per SIMD store (four warps x sixteen FSW instructions).
        assert len(set(offsets)) == len(writes) == 64
        if reference_offsets is None:
            reference_offsets = offsets
        assert offsets == reference_offsets
        first, last = writes[0][0], writes[-1][0]
        ack_read = None
        if tile >= 2:
            ack_read = min(a["cycle"] for a in atomics if a["addr"] == base + (slot + 2) * 128
                           and a["port"] == 0 and a["op"] == 2 and a["old"] == seq - 2)
            assert previous < ack_read < first
        assert first <= last < publish
        rows.append(dict(policy=policy, tile=tile, slot=slot, store_instructions=len(writes),
                         old_ack_read="" if ack_read is None else ack_read - launch,
                         first_store=first-launch, last_store=last-launch, ready_publish=publish-launch,
                         ack_to_first_store="" if ack_read is None else first-ack_read))
    assert sum(len(s) for s in stores) == sum(r["store_instructions"] for r in rows)
    if policy == "pair":
        for i in range(0, tile_count-1, 2):
            assert rows[i + 1]["last_store"] < rows[i]["ready_publish"] < rows[i + 1]["ready_publish"]
    return rows, reference_offsets


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--single-core-trace", type=Path, default=HERE.parent / "gemm_trace/results/rtl_core_split.log.gz")
    args = parser.parse_args()
    with (args.out / "store_pcs.csv").open(newline="") as f:
        pcs = list(csv.DictReader(f))
    output, patterns = [], []
    for policy, log in (("single", args.single_core_trace), ("pair", args.out / "rtl_pair_core.log.gz")):
        rows, offsets = check_policy(args.out, policy, log, {r["pc"] for r in pcs if r["policy"] == policy})
        output.extend(rows)
        patterns.append(offsets)
    assert patterns[0] == patterns[1]
    with (args.out / "slot_stores.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=output[0])
        writer.writeheader()
        writer.writerows(output)
    print("Checked 256 producer FSW handshakes per policy and both old acknowledgments before reuse.")


if __name__ == "__main__":
    main()
