"""Validate independent launches and measure long-stream latency and output timing."""
import argparse
import csv
from functools import lru_cache
import gzip
import hashlib
from pathlib import Path
import re
import struct
import sys

HERE = Path(__file__).resolve().parent
CONTROL = HERE.parent / "eight_heavy56_w4" / "results"
sys.path.insert(0, str(HERE.parent))
from batched_publish.analyze import fields
from factorial_eight_fused.analyze import unique
from factorial_queue_eight.run_rtl import hashes_from

TILES = (8, 16, 32, 64, 96, 128)
MODES = ("fused", "w4", "w8")
F32, U32 = struct.Struct("<f"), struct.Struct("<I")


def reference(sizes):
    """Independent binary32 result per prefix; all sizes share B and an A prefix."""
    k, n = 256, 128
    state = 1

    def samples(count):
        nonlocal state
        for _ in range(count):
            state = (1664525 * state + 1013904223) & 0xffffffff
            yield state % 33 - 16

    a = list(samples(64 * k))
    b = list(samples(k * n))
    a[:k] = [0] * k
    b[::n] = [0] * k
    a.extend(samples((16 * max(sizes) - 64) * k))
    columns = [b[j::n] for j in range(n)]

    @lru_cache(maxsize=None)
    def post(dot):
        # Dot is exact. The product by 63/64 plus 1/32 fits in binary64
        # for these FP32 values; round once to binary32 after each recurrence.
        y = max(0, dot) / 256
        for _ in range(56):
            y, = F32.unpack(F32.pack(y * (63 / 64) + 1 / 32))
        return U32.unpack(F32.pack(y))[0]

    stops = {4, *sizes}
    result = {}
    h = 14695981039346656037
    positive = negative = zero = 0
    for row in range(16 * max(sizes)):
        src = a[row*k:(row+1)*k]
        for col in columns:
            dot = sum(x*y for x, y in zip(src, col))
            h = ((h ^ post(dot)) * 1099511628211) & 0xffffffffffffffff
            positive += dot > 0
            negative += dot < 0
            zero += dot == 0
        if (row + 1) % 16 == 0 and (row + 1) // 16 in stops:
            result[(row + 1)//16] = dict(output_hash=h, positive=positive, negative=negative, zero=zero)
    return result


def stores():
    manifest = hashes_from(CONTROL / "images.sha256")
    with gzip.open(CONTROL / "kernel.dump.gz", "rb") as fp:
        dump = fp.read()
    assert hashlib.sha256(dump).hexdigest() == manifest["spatial_gemm_eight_heavy56_w4/kernel.dump"]
    # Check encoding as well as objdump's mnemonic. 0x23 and 0x27 with
    # funct3=2 encode integer and scalar floating-point word stores.
    pcs = set()
    for match in re.finditer(rb"^\s*([a-f0-9]+):\s+([a-f0-9]{8})\s+(?:sw|fsw)\s", dump, re.M):
        pc, inst = (int(x, 16) for x in match.groups())
        assert (inst & 127) in (0x23, 0x27) and (inst >> 12) & 7 == 2
        pcs.add(pc)
    assert pcs
    return pcs


def host(lines, tiles, mode, gold):
    split = mode != "fused"
    flags = f"{tiles-1},{tiles}" if split else "0,0"
    assert lines[-1] == "PASSED!"
    assert unique(lines, "PLACEMENT ") == ("PLACEMENT requested=0,1" if split else "PLACEMENT requested=default")
    assert unique(lines, "FLAGS ") == f"FLAGS ready={flags} ack={flags}"
    assert unique(lines, "HEAVY ") == f"HEAVY fmas_per_element=56 post_warps={8 if mode == 'w8' else 4}"
    assert unique(lines, "LAUNCH ") == f"LAUNCH block_threads={256 if split else 128}"
    assert unique(lines, "PREFIX ") == f"PREFIX elements=8192 output_hash={gold[4]['output_hash']}"
    result = fields(unique(lines, "RESULT "))
    assert result["mode"] == ("split" if split else "fused")
    for key, value in dict(M=tiles*16, N=128, K=256, seed=1, errors=0, slot_errors=0,
                           flag_errors=0, **gold[tiles]).items():
        assert int(result[key]) == value, (key, result[key], value)
    stage = {k: int(v) for k, v in fields(unique(lines, "STAGES ")).items()}
    assert (stage["core0"], stage["core1"]) == (0, 1)
    owned = tiles if split else tiles // 2
    assert stage["tiles0"] == stage["tiles1"] == owned
    assert stage["tcu0"] == owned * 2048 and stage["tcu1"] == (0 if split else owned * 2048)
    if not split:
        assert stage["wait0"] == stage["wait1"] == 0
    return result, stage


def inputs(lines):
    pairs = [line[6:].split("=", 1) for line in lines if line.startswith("INPUT ")]
    assert pairs and len(dict(pairs)) == len(pairs)
    assert all(re.fullmatch(r"[a-f0-9]{64}", v) for _, v in pairs)
    return dict(pairs)


def rtl(lines, tiles, mode, store_pcs):
    begin = int(unique(lines, "RUN_BEGIN ").split()[1])
    finish = unique(lines, "RUN_END ").split()
    assert finish[2:] == ["busy=0"]
    cycles = int(finish[1]) - begin
    scan = int(fields(unique(lines, "LONG_SCAN "))["cycles"])
    assert 0 <= scan <= cycles
    pcs = [int(fields(s)["pc"], 16) for s in lines if s.startswith("LONG_Y_PC ")]
    assert pcs and len(set(pcs)) == len(pcs) and set(pcs) <= store_pcs
    trace = []
    for line in lines:
        if not line.startswith("LONG_TILE "):
            continue
        e = {k: int(v) for k, v in fields(line).items()}
        i = e["tile"]
        assert i == len(trace) and e["count"] == 64
        core = i % 2 if mode == "fused" else 1
        assert e["core_mask"] == 1 << core
        first, last = e["first"] - begin, e["last"] - begin
        assert 0 <= first < last < cycles
        trace.append(dict(tiles=tiles, mapping=mode, tile=i, core=core,
                          accepted_output_stores=e["count"], first_store=first, last_store=last))
    assert len(trace) == tiles
    last_edges = sorted(t["last_store"] for t in trace)
    # Use chronological output counts because the fused cores operate independently.
    # From two complete outputs to N-2 complete outputs, excluding both end pairs.
    interior = (last_edges[-3] - last_edges[1]) / (tiles-4)
    return dict(cycles=cycles, cycles_per_tile=cycles/tiles, scan_cycles=scan,
                non_scan_cycles=cycles-scan, first_output=last_edges[0],
                last_output=last_edges[-1], drain=cycles-last_edges[-1],
                interior_cycles_per_tile=interior), trace


def rows(path):
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def check_control(mode, stats, trace):
    """Archived same-device-image 8-tile runs have a different, detailed observer."""
    old, = (r for r in rows(CONTROL / "summary.csv") if r["mapping"] == mode)
    assert int(old["device_cycles"]) == stats["cycles"] and int(old["any_l2_scan_cycles"]) == stats["scan_cycles"]
    expected = [r for r in rows(CONTROL / "tile_service.csv") if r["mapping"] == mode]
    assert len(expected) == len(trace)
    for t, previous in zip(trace, expected):
        assert (t["tile"], t["first_store"], t["last_store"]) == tuple(
            int(previous[key]) for key in ("tile", "first_output_store", "last_output_store"))


def write(path, records):
    if not records:
        return
    with path.open("w", newline="", encoding="utf-8") as stream:
        w = csv.DictWriter(stream, fieldnames=records[0])
        w.writeheader()
        w.writerows(records)


def analyze(out, sizes, include_simx, rtl_dir=None):
    rtl_dir = rtl_dir or out
    primary = hashes_from(out / "images.sha256")
    archive = hashes_from(CONTROL / "images.sha256")
    image = primary["spatial_gemm_long_heavy56/kernel.vxbin"]
    assert image == archive["spatial_gemm_eight_heavy56_w4/kernel.vxbin"]
    seed_ref, pcs = reference(sizes), stores()
    archived_rtl = inputs((CONTROL/"rtl_w4.log").read_text().splitlines())
    signatures = {}
    summary, tiles_out, comparisons, slopes, simx_out, pairs_out = [], [], [], [], [], []
    for n in sizes:
        for mode in MODES:
            for backend in (("rtl", "simx") if include_simx else ("rtl",)):
                path = (rtl_dir if backend == "rtl" else out) / f"{backend}_{mode}_t{n}.log"
                try:
                    lines = path.read_text(encoding="utf-8").splitlines()
                    sig = inputs(lines)
                    assert sig == signatures.setdefault(backend, sig)
                    assert sig["kernel_sha256"] == image
                    assert sig["host_sha256"] == primary["spatial_gemm_long_heavy56/spatial_gemm"]
                    res, stage = host(lines, n, mode, seed_ref)
                    if backend == "simx":
                        assert int(res["cycles"]) == int(res["cycles1"])
                        simx_out.append(dict(tiles=n, mapping=mode, host_mcycle=int(res["cycles"]),
                                             output_hash=res["output_hash"]))
                        continue
                    assert sig["config_sha256"] == archived_rtl["config_sha256"]
                    assert "observer_sha256" in sig
                    stats, trace = rtl(lines, n, mode, pcs)
                    if n == 8 and mode != "fused":
                        check_control(mode, stats, trace)
                    summary.append(dict(tiles=n, mapping=mode, **stats, producer_wait=stage["wait0"],
                                        consumer_wait=stage["wait1"], checked_outputs=n*2048,
                                        output_hash=res["output_hash"]))
                    tiles_out.extend(trace)
                    previous = 0
                    for even in range(0, n, 2):
                        finish = max(previous, trace[even]["last_store"], trace[even+1]["last_store"])
                        pairs_out.append(dict(tiles=n, mapping=mode, through_tile=even+1,
                                              all_previous_outputs_issued=finish,
                                              elapsed_since_previous_pair=finish-previous))
                        previous = finish
                except (ValueError, KeyError, AssertionError) as exc:
                    raise ValueError(f"Verification failed for {path.name}: {exc}") from exc
    index = {(r["tiles"], r["mapping"]): r for r in summary}
    simx_index = {(r["tiles"], r["mapping"]): r["host_mcycle"] for r in simx_out}
    for i, n in enumerate(sizes):
        base = index[n, "fused"]
        for mode in MODES:
            entry = index[n, mode]
            if i:
                prev_n = sizes[i-1]
                prev = index[prev_n, mode]
                delta = entry["cycles"] - prev["cycles"]
                slopes.append(dict(from_tiles=prev_n, to_tiles=n, mapping=mode, added_cycles=delta,
                                   cycles_per_added_tile=delta/(n-prev_n)))
            if mode != "fused":
                gap = entry["cycles"] - base["cycles"]
                scan_gap = entry["scan_cycles"] - base["scan_cycles"]
                comparison = dict(tiles=n, mapping=mode, fused=base["cycles"], split=entry["cycles"],
                                  split_minus_fused=gap, split_over_fused=entry["cycles"]/base["cycles"],
                                  scan_difference=scan_gap, non_scan_difference=gap-scan_gap)
                if include_simx:
                    fused, split = simx_index[n, "fused"], simx_index[n, mode]
                    comparison.update(simx_mcycle_fused=fused, simx_mcycle_split=split,
                                      simx_mcycle_split_over_fused=split/fused)
                comparisons.append(comparison)
    write(out/"summary.csv", summary)
    write(out/"tile_progress.csv", tiles_out)
    write(out/"pair_progress.csv", pairs_out)
    write(out/"comparison.csv", comparisons)
    write(out/"marginal.csv", slopes)
    write(out/"simx_summary.csv", simx_out)
    print(f"Verified {len(summary)} RTL launches and {len(simx_out)} SimX launches.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path, nargs="?", default=HERE/"results")
    p.add_argument("--tiles", nargs="+", type=int, default=TILES)
    p.add_argument("--rtl-only", action="store_true")
    p.add_argument("--rtl-dir", type=Path, help="Folder of accepted RTL logs from one model build")
    a = p.parse_args()
    if sorted(set(a.tiles)) != list(a.tiles) or any(t < 8 or t > 128 or t % 4 for t in a.tiles):
        p.error("Use unique, increasing tile counts divisible by four in [8, 128].")
    analyze(a.out, a.tiles, not a.rtl_only, a.rtl_dir)
