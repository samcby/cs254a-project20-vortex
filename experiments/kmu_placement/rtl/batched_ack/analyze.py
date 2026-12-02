"""Compare per-tile and paired acknowledgments on the paired-publish RTL kernel."""
import argparse
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from batched_publish.analyze import FOUR_TILE_HASH, analyze, fields, ticks, write

POLICIES = ("single_ack", "pair_ack")
CONTROL = HERE.parent / "batched_publish/results/rtl_pair.log"
EVENTS = ("RUN_", "L2_AMO ", "FENCE ", "ACTIVE ", "SCAN ", "PLACEMENT ", "STAGES ", "RESULT ", "PASSED!")


def accepted_polls(lines, handoffs, launch, scan):
    """Count completed L2 reads on port 0. The issue/return edges live at the core."""
    atomics = [{k: int(v, 0) for k, v in fields(s).items()} for s in lines if s.startswith("L2_AMO ")]
    ack_addr = {event["new"]: event["addr"] for event in atomics if event["op"] == 3 and event["port"] == 2}
    # Each slot's address repeats. A successful AMO ends precisely one
    # generation, including the case where the first poll already sees its ACK.
    batches = []
    reads = []
    for event in atomics:
        if event["port"] == 0 and event["op"] == 2:
            seq = len(batches) + 1
            assert seq <= len(handoffs) - 2 and event["addr"] == ack_addr[seq]
            reads.append(event)
            if event["old"] == seq:
                batches.append(reads)
                reads = []
    assert not reads and len(batches) == len(handoffs) - 2
    windows = []
    for tile, reads in enumerate(batches):
        row = handoffs[tile]
        seq = row["sequence"]
        assert all(event["old"] < seq for event in reads[:-1]) and reads[-1]["old"] == seq
        begin, end = reads[0]["cycle"] - launch, reads[-1]["cycle"] - launch
        ack = row["ack_publish"]
        assert end == row["ack_read_before_reuse"] and ack < end
        assert all(event["cycle"] < launch + ack for event in reads[:-1])
        span = set(range(launch + begin, launch + end))
        windows.append(dict(policy=row["policy"], reused_for_tile=tile+2, slot=tile%2, old_sequence=seq,
                            first_l2_ack_poll=begin, ack_publish=ack, successful_l2_ack_poll=end,
                            failed_polls=len(reads)-1, polling_before_ack=int(begin < ack),
                            first_poll_to_success=end-begin, first_poll_to_ack=max(ack-begin, 0),
                            success_after_both_available=end-max(ack, begin),
                            scan_during_poll_span=len(span & scan), no_scan_during_poll_span=len(span - scan)))
    assert all(a["successful_l2_ack_poll"] < b["first_l2_ack_poll"] for a, b in zip(windows, windows[1:]))
    return windows


def fence_episodes(changes, policy, launch, tiles, scan, *, paired_publish, paired_ack):
    labels = [[], []]
    batch_size = 2 if paired_publish else 1
    for tile in range(0, len(tiles), batch_size):
        labels[0].extend(("publish", tile, tile+batch_size-1, i) for i in range(1, 5))
    for tile in range(len(tiles)):
        labels[1].append(("acquire", tile, tile, 1))
        if not paired_ack or tile % 2 == 1:
            first = tile-1 if paired_ack else tile
            labels[1].append(("release", first, tile, 1))
    rows = []
    for core in (0, 1):
        edges = changes["FENCE"][core]
        spans = [(t, u) for (t, v), (u, w) in zip(edges, edges[1:]) if v == 1 and w == 0]
        assert len(spans) == len(labels[core])
        for (start, stop), (event, first, last, ordinal) in zip(spans, labels[core]):
            begin, end = start - launch, stop - launch
            if core == 0:
                assert (tiles[first-1]["ready_publish"] if first else 0) < begin < end < tiles[first]["ready_publish"]
            else:
                assert tiles[last]["ready_read"] < begin < end < tiles[first]["ack_publish"]
                if event == "acquire" and last + 1 < len(tiles):
                    assert end < tiles[last+1]["ready_read"]
            rows.append(dict(policy=policy, core=core, operation=event, first_tile=first, last_tile=last,
                             fence_ordinal=ordinal, begin=begin, end=end, cycles=end-begin,
                             scan_cycles=len(scan.intersection(range(start, stop))),
                             bank0_scan_starts=sum(start <= t < stop and state == 3 for t, state in changes["SCAN"][0])))
    return rows


def decode(log, policy, *, paired_publish=True, paired_ack=None, tile_count=4, output_hash=FOUR_TILE_HASH):
    if paired_ack is None:
        paired_ack = policy == "pair_ack"
    producer_fences = tile_count*(2 if paired_publish else 4)
    consumer_fences = tile_count + (tile_count//2 if paired_ack else tile_count)
    summary, tiles = analyze(log, policy, expected_fences=(producer_fences, consumer_fences),
                             tile_count=tile_count, output_hash=output_hash)
    raw = log.read_text().splitlines()
    launch, end = summary["launch_edge"], summary["idle_edge"]
    changes = {"FENCE": [[], []], "SCAN": [[], [], [], []]}
    for line in raw:
        parts = line.split()
        if parts and parts[0] in changes:
            cycle, unit, value = map(int, parts[1:])
            changes[parts[0]][unit].append((cycle, value))
    scan = set.union(*(ticks(h, 3, launch, end) for h in changes["SCAN"]))
    windows = accepted_polls(raw, tiles, launch, scan)
    episodes = fence_episodes(changes, policy, launch, tiles, scan,
                              paired_publish=paired_publish, paired_ack=paired_ack)
    if paired_ack:
        for a, b in zip(tiles[::2], tiles[1::2]):
            assert a["ready_read"] < b["ready_read"] < a["ack_publish"] < b["ack_publish"]
    else:
        for a, b in zip(tiles, tiles[1:]):
            assert a["ack_publish"] < b["ready_read"]
    stages, = [fields(s) for s in raw if s.startswith("STAGES ")]
    first_ready_edge = launch + tiles[0]["ready_publish"]
    first_ack = tiles[0]["ack_publish"]
    producer, consumer = [ticks(h, 1, launch, end) for h in changes["FENCE"]]
    summary.update(first_ack=first_ack, first_ack_to_idle=summary["device_cycles"]-first_ack,
                   producer_wait_counter=int(stages["wait0"]), consumer_wait_counter=int(stages["wait1"]),
                   producer_l2_poll_cycles=sum(r["first_poll_to_success"] for r in windows),
                   producer_l2_wait_before_ack=sum(r["first_poll_to_ack"] for r in windows),
                   failed_producer_l2_polls=sum(r["failed_polls"] for r in windows),
                   scan_before_first_ready=sum(t < first_ready_edge for t in scan),
                   bank0_scans_before_first_ready=sum(launch <= t < first_ready_edge and v == 3
                                                      for t, v in changes["SCAN"][0]),
                   scan_only_producer_fence=len((scan & producer) - consumer),
                   scan_only_consumer_fence=len((scan & consumer) - producer),
                   scan_both_fences=len(scan & producer & consumer))
    assert (summary["scan_only_producer_fence"] + summary["scan_only_consumer_fence"]
            + summary["scan_both_fences"] + summary["scan_only_cycles"] == len(scan))
    for core, role in ((0, "producer"), (1, "consumer")):
        assert sum(r["cycles"] for r in episodes if r["core"] == core) == summary[f"{role}_fence_cycles"]
    return summary, tiles, windows, episodes


def main(out, matched_layout=False):
    cases = [out / f"rtl_{p}.log" for p in POLICIES]
    if matched_layout:
        folders = ("spatial_gemm_ack_layout_single", "spatial_gemm_ack_layout_pair")
    else:
        folders = ("spatial_gemm_publish_pair", "spatial_gemm_ack_pair")
        observed = [[s for s in path.read_text().splitlines() if s.startswith(EVENTS)] for path in (CONTROL, cases[0])]
        assert observed[0] == observed[1], "single-ack control differs from the paired-publish RTL reference"
        print(f"Matched {len(observed[0])} control events and results with the preceding experiment.")
    manifests = []
    for path in cases:
        data = {}
        for line in path.read_text().splitlines():
            if line.startswith("INPUT "):
                data.update(fields(line))
        manifests.append(data)
    h0, h1 = manifests
    assert h0["kernel_sha256"] != h1["kernel_sha256"]
    hashes = {name: digest for digest, name in
              (line.split() for line in (out / "images.sha256").read_text().splitlines())}
    for manifest, folder in zip(manifests, folders):
        assert hashes[folder + "/kernel.vxbin"] == manifest["kernel_sha256"]
        assert hashes[folder + "/spatial_gemm"] == manifest["host_sha256"]
    for key in ("observer_sha256", "host_sha256", "config_sha256"):
        assert h0[key] == h1[key], key
    summaries, handoffs, windows, episodes = [], [], [], []
    for policy, path in zip(POLICIES, cases):
        s, t, w, e = decode(path, policy)
        summaries.append(s)
        handoffs.extend(t)
        windows.extend(w)
        episodes.extend(e)
    if matched_layout:
        # With the same code layout, verify that the traces agree through the
        # first tile's work, up to the first release skipped by the pair case.
        streams = [[line for line in path.read_text().splitlines() if line.startswith(EVENTS)] for path in cases]
        n = next(i for i, (a, b) in enumerate(zip(*streams)) if a != b)
        release = next(row for row in episodes if row["policy"] == "single_ack" and row["operation"] == "release")
        release_edge = summaries[0]["launch_edge"] + release["begin"]
        assert streams[0][n] == f"FENCE {release_edge} 1 1"
        assert summaries[0]["first_ready_publish"] == summaries[1]["first_ready_publish"]
        print(f"{n} identical RTL trace records precede the first single-tile release fence at edge {release_edge}.")
    write(out / "summary.csv", summaries)
    write(out / "handoffs.csv", handoffs)
    write(out / "l2_ack_waits.csv", windows)
    write(out / "fence_intervals.csv", episodes)
    original, batched = summaries
    comparison = [dict(metric=k, single_ack=v, pair_ack=batched[k], pair_minus_single=batched[k]-v)
                  for k, v in original.items() if isinstance(v, int) and k not in ("launch_edge", "idle_edge")]
    write(out / "comparison.csv", comparison)
    print("Verified both device images, common host, model/observer and both CPU/slot checks.")
    for row in comparison:
        print(f"{row['metric']} {row['single_ack']} {row['pair_ack']} {row['pair_minus_single']:+}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path, nargs="?", default=HERE / "results")
    parser.add_argument("--matched-layout", action="store_true", help="use the layout-control image manifest")
    args = parser.parse_args()
    main(args.out, args.matched_layout)
