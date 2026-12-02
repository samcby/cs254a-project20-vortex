"""Validate two four-tile launches and compare publication and cache scan timing."""
import argparse
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "gemm_trace"))
from rtl_fence_decode import fields, ticks, write


FOUR_TILE_HASH = "8943531074603557669"


def host_check(lines, *, tile_count=4, output_hash=FOUR_TILE_HASH):
    assert lines[-1] == "PASSED!" and lines.count("PLACEMENT requested=0,1") == 1
    stages, = [fields(line) for line in lines if line.startswith("STAGES ")]
    result, = [fields(line) for line in lines if line.startswith("RESULT ")]
    expected_stages = dict(core0=0, core1=1, tiles0=tile_count, tiles1=tile_count,
                           tcu0=128*tile_count, tcu1=0)
    assert all(int(stages[k]) == v for k, v in expected_stages.items()), stages
    expected = dict(mode="split", M=str(16*tile_count), N="128", K="16", seed="1", errors="0",
                    slot_errors="0", flag_errors="0", output_hash=str(output_hash))
    assert all(result[k] == v for k, v in expected.items()), result
    assert sum(int(result[k]) for k in ("positive", "negative", "zero")) == 2048*tile_count
    return result


def queue_handoffs(events, begin, end, policy, tile_count=4):
    """Replay all slot flags, including failed polls, in L2 serialization order."""
    stores = [e for e in events if e["op"] == 3]
    assert tile_count >= 2 and tile_count % 2 == 0 and len(stores) == 2*tile_count
    base = min(e["addr"] for e in stores)
    # TileQueue starts with ready[2] followed by ack[2], each flag 128B aligned.
    addresses = [base + offset for offset in (0, 128, 256, 384)]
    values = dict.fromkeys(addresses, 0)
    next_read = {0: 1, 2: 1}  # L2 port 0 polls ack; port 2 polls ready.
    rows = [dict(policy=policy, tile=i, slot=i % 2, sequence=i + 1) for i in range(tile_count)]
    last_tick = begin
    for event in events:
        cycle, addr, port = event["cycle"], event["addr"], event["port"]
        assert last_tick <= cycle < end and addr in values and event["old"] == values[addr]
        last_tick = cycle
        assert port in next_read
        if event["op"] == 2:
            sequence = next_read[port]
            assert sequence <= (tile_count - 2 if port == 0 else tile_count)
            expected_addr = addresses[(sequence - 1) % 2 + (2 if port == 0 else 0)]
            assert addr == expected_addr and event["rhs"] == 0 and event["new"] == values[addr]
            if event["old"] != sequence:
                assert event["old"] < sequence
                continue
            key = "ack_read_before_reuse" if port == 0 else "ready_read"
            next_read[port] += 1
        else:
            assert event["op"] == 3
            sequence = event["rhs"]
            assert 1 <= sequence <= tile_count
            expected_addr = addresses[(sequence - 1) % 2 + (2 if port == 2 else 0)]
            assert addr == expected_addr and values[addr] == max(sequence - 2, 0)
            assert event["new"] == sequence
            values[addr] = sequence
            key = "ready_publish" if port == 0 else "ack_publish"
        row = rows[sequence - 1]
        assert key not in row
        row[key] = cycle - begin
    assert next_read == {0: tile_count-1, 2: tile_count+1}
    assert [values[a] for a in addresses] == [tile_count-1, tile_count]*2
    for row in rows:
        assert row["ready_publish"] < row["ready_read"] < row["ack_publish"]
        if row["tile"] < tile_count - 2:
            # This sampler records flags. Actual payload writes are a different signal.
            assert row["ack_publish"] < row["ack_read_before_reuse"] < rows[row["tile"] + 2]["ready_publish"]
        else:
            row["ack_read_before_reuse"] = ""
        row["ready_to_read"] = row["ready_read"] - row["ready_publish"]
        row["read_to_ack"] = row["ack_publish"] - row["ready_read"]
    return rows


def analyze(log, policy, expected_fences=None, *, tile_count=4, output_hash=FOUR_TILE_HASH):
    lines = log.read_text().splitlines()
    result = host_check(lines, tile_count=tile_count, output_hash=output_hash)
    begin, = [int(line.split()[1]) for line in lines if line.startswith("RUN_BEGIN ")]
    end, = [int(line.split()[1]) for line in lines if line.startswith("RUN_END ") and line.endswith("busy=0")]
    assert begin < end
    events = [{k: int(v, 0) for k, v in fields(line).items()} for line in lines if line.startswith("L2_AMO ")]
    handoffs = queue_handoffs(events, begin, end, policy, tile_count)
    changes = {"ACTIVE": [[], []], "FENCE": [[], []], "SCAN": [[], [], [], []]}
    for line in lines:
        tokens = line.split()
        if tokens and tokens[0] in changes:
            cycle, unit, value = map(int, tokens[1:])
            changes[tokens[0]][unit].append((cycle, value))
    for histories in changes.values():
        for signal in histories:
            assert signal and signal[0][0] <= begin
            assert all(left[0] < right[0] for left, right in zip(signal, signal[1:]))

    def starts(signal, target):
        return [cycle for cycle, value in signal if begin <= cycle < end and value == target]

    for unit, signal in enumerate(changes["ACTIVE"]):
        assert len(ticks(signal, 1, begin, end)) == int(result["cycles" if unit == 0 else "cycles1"])
    fences = [ticks(signal, 1, begin, end) for signal in changes["FENCE"]]
    fence_starts = [starts(signal, 1) for signal in changes["FENCE"]]
    # The publication experiment uses four writer warps and per-tile acks.
    # Other users of this trace format can supply their kernel's fence counts.
    if expected_fences is None:
        expected_fences = (tile_count*(4 if policy == "single" else 2), 2*tile_count)
    assert tuple(map(len, fence_starts)) == expected_fences
    scans = [ticks(signal, 3, begin, end) for signal in changes["SCAN"]]
    sweeps = [starts(signal, 3) for signal in changes["SCAN"]]
    union = fences[0] | fences[1]
    scan = set.union(*scans)
    for row in handoffs:
        consumer_window = set(range(begin + row["ready_read"], begin + row["ack_publish"]))
        row["producer_fences_started_at_ready"] = sum(t <= begin + row["ready_publish"] for t in fence_starts[0])
        row["producer_fence_read_to_ack"] = len(fences[0] & consumer_window)
        row["consumer_fence_read_to_ack"] = len(fences[1] & consumer_window)
        row["l2_scan_read_to_ack"] = len(scan & consumer_window)
    summary = dict(policy=policy, launch_edge=begin, idle_edge=end, device_cycles=end-begin,
                   first_ready_publish=handoffs[0]["ready_publish"], first_ready_read=handoffs[0]["ready_read"],
                   first_ready_to_idle=end-begin-handoffs[0]["ready_publish"],
                   final_ack=handoffs[-1]["ack_publish"], final_ack_to_idle=end-begin-handoffs[-1]["ack_publish"],
                   producer_fences=len(fence_starts[0]), consumer_fences=len(fence_starts[1]),
                   producer_fence_cycles=len(fences[0]), consumer_fence_cycles=len(fences[1]),
                   both_fence_cycles=len(fences[0] & fences[1]), any_fence_cycles=len(union),
                   any_l2_scan_cycles=len(scan), cycles_without_l2_scan=end-begin-len(scan),
                   fence_and_scan_cycles=len(union & scan), fence_only_cycles=len(union - scan),
                   scan_only_cycles=len(scan - union), neither_cycles=end-begin-len(union | scan))
    for bank, transitions in enumerate(sweeps):
        summary[f"bank{bank}_scans"] = len(transitions)
        summary[f"bank{bank}_scans_started_during_producer_fence"] = sum(t in fences[0] for t in transitions)
        summary[f"bank{bank}_scans_started_during_consumer_fence"] = sum(t in fences[1] for t in transitions)
    assert sum(summary[k] for k in ("fence_and_scan_cycles", "fence_only_cycles", "scan_only_cycles", "neither_cycles")) == end - begin
    summary.update(output_hash=result["output_hash"], output_errors=int(result["errors"]),
                   slot_errors=int(result["slot_errors"]), flag_errors=int(result["flag_errors"]))
    return summary, handoffs


def main(out):
    images = {name: sha for sha, name in (line.split() for line in (out / "images.sha256").read_text().splitlines())}
    observers = []
    for policy, app in (("single", "spatial_gemm"), ("pair", "spatial_gemm_publish_pair")):
        image_info = {}
        with (out / f"rtl_{policy}.log").open() as stream:
            for line in stream:
                if not line.startswith("INPUT "):
                    break
                image_info.update(fields(line))
        assert image_info["kernel_sha256"] == images[app + "/kernel.vxbin"]
        assert image_info["host_sha256"] == images[app + "/spatial_gemm"] == images["spatial_gemm/spatial_gemm"]
        observers.append(image_info["observer_sha256"])
    assert observers[0] == observers[1]
    assert images["spatial_gemm/kernel.vxbin"] != images["spatial_gemm_publish_pair/kernel.vxbin"]
    single, single_tiles = analyze(out / "rtl_single.log", "single")
    pair, pair_tiles = analyze(out / "rtl_pair.log", "pair")
    write(out / "summary.csv", [single, pair])
    write(out / "handoffs.csv", single_tiles + pair_tiles)
    metadata = {"policy", "launch_edge", "idle_edge", "output_hash", "output_errors", "slot_errors", "flag_errors"}
    comparison = [dict(metric=k, single=v, pair=pair[k], pair_minus_single=pair[k]-v)
                  for k, v in single.items() if k not in metadata]
    write(out / "comparison.csv", comparison)
    print("Verified 8,192 outputs, 4,096 final payload words, placement and both slot generations in each run.")
    for row in comparison:
        print(f'{row["metric"]}: {row["single"]} -> {row["pair"]} ({row["pair_minus_single"]:+})')


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path, nargs="?", default=HERE / "results")
    main(parser.parse_args().out)
