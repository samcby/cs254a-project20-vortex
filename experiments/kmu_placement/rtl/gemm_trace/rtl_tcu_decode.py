"""Assign accepted uops to output tiles and check every stage against the RTL valid bits."""
import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path


def write(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def decode(out, mapping):
    log = (out / f"rtl_tcu_{mapping}.log").read_text()
    assert log.splitlines()[-1] == "PASSED!"
    result, = [dict(part.split("=") for part in line.split()[1:]) for line in log.splitlines() if line.startswith("RESULT ")]
    assert (result["mode"], result["M"], result["N"], result["K"], result["seed"]) == (mapping, "64", "128", "16", "1")
    assert result["output_hash"] == "8943531074603557669" and all(result[k] == "0" for k in ("errors", "slot_errors", "flag_errors"))
    host, = [dict(part.split("=") for part in line.split()[1:]) for line in log.splitlines() if line.startswith("STAGES ")]
    cores = [int(host["core0"]), int(host["core1"])]
    assert sorted(cores) == [0, 1]
    owned = ([list(range(4)), []] if mapping == "split" else [[0, 2], [1, 3]])
    owned = dict(zip(cores, owned))
    states = defaultdict(list)
    actual = {}
    groups = defaultdict(list)
    for line in log.splitlines():
        if line.startswith(("FENCE ", "SCAN ")):
            key, cycle, mask = line.split()
            states[key].append((int(cycle), int(mask, 16)))
        elif line.startswith("TCU "):
            _, cy, cid, packed = line.split()
            cycle, core = int(cy), int(cid)
            for b in range(4):
                valid = (int(packed, 16) >> (b * 5)) & 31
                if valid:
                    actual[core, b, cycle] = valid
                if valid & 16:
                    groups[core, b].append(cycle)

    def mask_at(key, cycle):
        return next(mask for at, mask in reversed(states[key]) if at <= cycle)

    # One reduction step per tile. Each block is fed from its own issue slice
    # and computes 32 FEDP uops per tile, in program order. Track uops even
    # when consecutive acceptance cycles share physical pipeline stages.
    expected = defaultdict(int)
    activity = defaultdict(Counter)
    for core in cores:
        tiles = owned[core]
        assert int(host[f"tcu{core}"]) == len(tiles) * 128
        for b in range(4):
            uops = groups[core, b]
            assert len(uops) == len(tiles) * 32
            for idx, accepted in enumerate(uops):
                tile = tiles[idx // 32]
                activity[core, tile, accepted]["accepts"] += 1
                for age in range(5):
                    cycle = accepted + age
                    expected[core, b, cycle] |= 16 >> age
                    row = activity[core, tile, cycle]
                    row["valid_slots"] += 1
                    row["block_mask"] |= 1 << b
    assert dict(expected) == actual

    rows, summaries = [], []
    for core in cores:
        for tile in owned[core]:
            selected = []
            for c, t, cy in sorted(activity):
                if (c, t) != (core, tile):
                    continue
                v = activity[c, t, cy]
                selected.append(dict(mapping=mapping, core=c, tile=t, cycle=cy, accepts=v["accepts"],
                                     valid_slots=v["valid_slots"], active_block_mask=v["block_mask"],
                                     fence_mask=mask_at("FENCE", cy), scan_mask=mask_at("SCAN", cy)))
            accepts = [r for r in selected if r["accepts"]]
            assert sum(r["accepts"] for r in accepts) == 128
            assert sum(r["valid_slots"] for r in selected) == 128 * 5
            rows.extend(selected)
            peer = 1-core
            summaries.append(dict(mapping=mapping, core=core, tile=tile, uops=128,
                                  first_accept=accepts[0]["cycle"], last_accept=accepts[-1]["cycle"],
                                  last_valid=selected[-1]["cycle"], issue_cycles=len(accepts),
                                  valid_cycles=len(selected), issue_peer_fence=sum(bool(r["fence_mask"] & (1<<peer)) for r in accepts),
                                  valid_peer_fence=sum(bool(r["fence_mask"] & (1<<peer)) for r in selected),
                                  valid_own_fence=sum(bool(r["fence_mask"] & (1<<core)) for r in selected),
                                  valid_any_fence=sum(bool(r["fence_mask"]) for r in selected),
                                  valid_l2_scan=sum(bool(r["scan_mask"]) for r in selected)))
    return rows, summaries


def consumer_windows(out, activity):
    events = []
    for line in (out / "rtl_tcu_split.log").read_text().splitlines():
        if line.startswith("L2_AMO "):
            events.append({k: int(v, 0) for k,v in (word.split("=") for word in line.split()[1:])})
    rows = []
    previous_publication = 0
    for seq in range(1, 5):
        publish, = [e for e in events if e["port"] == 0 and e["op"] == 3 and e["rhs"] == seq]
        match, = [e for e in events if e["port"] == 2 and e["op"] == 2 and e["addr"] == publish["addr"]
                  and e["old"] == seq]
        ack, = [e for e in events if e["port"] == 2 and e["op"] == 3 and e["rhs"] == seq]
        assert publish["cycle"] < match["cycle"] < ack["cycle"]
        # Independent generation numbers match the ordinal grouping on each
        # block: every active cycle lies between consecutive L2 publications.
        active_tile = [r["cycle"] for r in activity if r["mapping"] == "split" and r["tile"] == seq - 1]
        assert previous_publication < min(active_tile) <= max(active_tile) < publish["cycle"]
        previous_publication = publish["cycle"]
        for name, begin in (("published_to_ack", publish["cycle"]), ("successful_read_to_ack", match["cycle"])):
            # Matching/ack boundaries are L2 serialization edges, not accesses
            # or retirements in either core. All intervals are half-open.
            end = ack["cycle"]
            current = [r for r in activity if r["mapping"] == "split" and begin <= r["cycle"] < end]
            next_tile = [r for r in current if r["tile"] == seq]
            other = [r for r in current if r["tile"] != seq]
            rows.append(dict(consumer_tile=seq-1, window=name, begin=begin, end=end, duration=end-begin,
                             next_tile=seq if seq < 4 else "", next_tile_uops=sum(r["accepts"] for r in next_tile),
                             next_tile_valid=len({r["cycle"] for r in next_tile}),
                             next_tile_valid_consumer_fence=sum(bool(r["fence_mask"] & 2) for r in next_tile),
                             next_tile_valid_l2_scan=sum(bool(r["scan_mask"]) for r in next_tile),
                             other_tiles=",".join(map(str, sorted({r["tile"] for r in other}))),
                             other_uops=sum(r["accepts"] for r in other),
                             other_valid=len({r["cycle"] for r in other})))
    return rows


def main(out):
    rows, summaries = [], []
    for mapping in ("fused", "split"):
        raw, tiles = decode(out, mapping)
        rows.extend(raw)
        summaries.extend(tiles)
    write(out / "rtl_tcu_activity.csv", rows)
    write(out / "rtl_tcu_tiles.csv", summaries)
    write(out / "rtl_tcu_overlap.csv", consumer_windows(out, rows))
    for row in summaries:
        print(row)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path, default=Path(__file__).resolve().parent / "results", nargs="?")
    main(p.parse_args().out.resolve())
