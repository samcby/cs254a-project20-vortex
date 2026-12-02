"""Validate the matched eight-tile fused and paired-queue RTL launches."""
import argparse
import csv
import gzip
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from batched_publish.analyze import fields, queue_handoffs, ticks, write
from factorial_queue_eight.run_rtl import check_eight, hashes_from
from factorial_queue_eight.verify_simx import reference

TILES = 8
HASH_KEYS = {"kernel_sha256", "host_sha256", "observer_sha256", "config_sha256"}


def unique(lines, prefix):
    line, = [s for s in lines if s.startswith(prefix)]
    return line


def check_fused(lines):
    assert lines[-1] == "PASSED!" and lines.count("PLACEMENT requested=default") == 1
    assert unique(lines, "FLAGS ") == "FLAGS ready=0,0 ack=0,0"
    assert unique(lines, "PREFIX ") == "PREFIX elements=8192 output_hash=8943531074603557669"
    stages = fields(unique(lines, "STAGES "))
    for key, value in dict(core0=0, core1=1, tiles0=4, tiles1=4, wait0=0, wait1=0, tcu0=512, tcu1=512).items():
        assert int(stages[key]) == value, (key, stages[key])
    result = fields(unique(lines, "RESULT "))
    assert result["mode"] == "fused"
    expected = dict(M=128, N=128, K=16, seed=1, output_hash=15631502380917375781, errors=0,
                    slot_errors=0, flag_errors=0, positive=7973, negative=8137, zero=274)
    for key, value in expected.items():
        assert int(result[key]) == value, (key, result[key])


def input_hashes(lines):
    items = [line.removeprefix("INPUT ").split("=", 1) for line in lines if line.startswith("INPUT ")]
    assert len(items) == len(dict(items))
    return dict(items)


def read_trace(folder, suffix):
    compact = (folder / f"rtl_{suffix}.log").read_text().splitlines()
    with gzip.open(folder / f"core_{suffix}.log.gz", "rt") as stream:
        full = stream.read().splitlines()
    observed = {fields(line)["core"] for line in full if line.startswith("CORE ")}
    assert observed == {"0", "1"}
    assert [s for s in full if not s.startswith("CORE ")] == compact
    return compact


def decode(lines, mapping):
    result = fields(unique(lines, "RESULT "))
    stage = fields(unique(lines, "STAGES "))
    start = int(unique(lines, "RUN_BEGIN ").split()[1])
    end_line = unique(lines, "RUN_END ").split()
    assert end_line[2:] == ["busy=0"]
    end = int(end_line[1])
    assert start < end
    duration = end-start

    changes = {"ACTIVE": [[], []], "FENCE": [[], []], "SCAN": [[], [], [], []]}
    for line in lines:
        words = line.split()
        if words and words[0] in changes:
            time, unit, value = map(int, words[1:])
            changes[words[0]][unit].append((time, value))
    for histories in changes.values():
        for h in histories:
            assert h and h[0][0] <= start
            assert all(a[0] < b[0] for a, b in zip(h, h[1:]))
    active = [ticks(h, 1, start, end) for h in changes["ACTIVE"]]
    assert [len(a) for a in active] == [int(result[k]) for k in ("cycles", "cycles1")]
    fence = set.union(*(ticks(h, 1, start, end) for h in changes["FENCE"]))
    scan = set.union(*(ticks(h, 3, start, end) for h in changes["SCAN"]))
    scan_count = [sum(start <= t < end and state == 3 for t, state in h) for h in changes["SCAN"]]
    assert len(set(scan_count)) == 1
    amos = [{k: int(v, 0) for k, v in fields(s).items()} for s in lines if s.startswith("L2_AMO ")]
    if mapping == "fused":
        assert not amos
    else:
        queue_handoffs(amos, start, end, mapping, TILES)
    return dict(mapping=mapping, tiles=TILES, launch_edge=start, idle_edge=end, device_cycles=duration,
                cycles_per_tile=duration/TILES, tiles_per_1000_cycles=TILES*1000/duration,
                busy_core0=len(active[0]), busy_core1=len(active[1]), both_cores_busy=len(active[0] & active[1]),
                any_fence_cycles=len(fence), any_l2_scan_cycles=len(scan), cycles_without_l2_scan=duration-len(scan),
                fence_and_scan_cycles=len(fence & scan), bank0_scan_starts=scan_count[0], l2_atomics=len(amos),
                wait0=int(stage["wait0"]), wait1=int(stage["wait1"]), tcu0=int(stage["tcu0"]), tcu1=int(stage["tcu1"]),
                tiles0=int(stage["tiles0"]), tiles1=int(stage["tiles1"]), output_hash=int(result["output_hash"]))


def main(out, paired):
    fused = read_trace(out, "fused")
    pp = read_trace(paired, "pp")
    simx = (out / "simx_fused.log").read_text().splitlines()
    for run in (fused, simx):
        check_fused(run)
    for run in (pp, (paired / "simx_pp.log").read_text().splitlines()):
        check_eight(run)
    cpu = reference()
    gold = [tuple(map(int, line.split())) for line in (paired / "cpu_reference.txt").read_text().splitlines()[1:]]
    assert cpu == gold
    for run in (fused, pp, simx):
        r = fields(unique(run, "RESULT "))
        assert tuple(int(r[k]) for k in ("output_hash", "positive", "negative", "zero")) == cpu[1][2:]
        pre = fields(unique(run, "PREFIX "))
        assert (int(pre["elements"]), int(pre["output_hash"])) == cpu[0][1:3]
    hashes = input_hashes(fused)
    assert hashes.keys() == HASH_KEYS and hashes == input_hashes(pp)
    images = hashes_from(paired / "images.sha256")
    assert hashes["kernel_sha256"] == images["spatial_gemm_factor_pp/kernel.vxbin"]
    assert hashes["host_sha256"] == images["spatial_gemm_factor_eight/spatial_gemm"]
    simx_inputs = input_hashes(simx)
    for k in ("kernel_sha256", "host_sha256"):
        assert hashes[k] == simx_inputs[k]
    assert unique(fused, "CONFIGS:") == unique(pp, "CONFIGS:")

    base, split = decode(fused, "fused"), decode(pp, "pp")
    with (paired / "summary.csv").open(newline="") as stream:
        archived, = [r for r in csv.DictReader(stream) if r["policy"] == "pp"]
    for k in ("launch_edge", "idle_edge", "device_cycles", "any_fence_cycles", "any_l2_scan_cycles",
              "cycles_without_l2_scan", "fence_and_scan_cycles", "output_hash"):
        assert split[k] == int(archived[k]), (k, split[k], archived[k])
    for key, old in (("bank0_scan_starts", "bank0_scans"), ("wait0", "producer_wait_counter"),
                     ("wait1", "consumer_wait_counter")):
        assert split[key] == int(archived[old])
    extra = split["device_cycles"]-base["device_cycles"]
    scan_extra = split["any_l2_scan_cycles"]-base["any_l2_scan_cycles"]
    other_extra = split["cycles_without_l2_scan"]-base["cycles_without_l2_scan"]
    assert extra == scan_extra+other_extra
    gap = dict(pp_minus_fused_cycles=extra, pp_minus_fused_cycles_per_tile=extra/TILES,
               pp_to_fused_latency_ratio=split["device_cycles"]/base["device_cycles"],
               pp_minus_fused_scan_cycles=scan_extra, pp_minus_fused_non_scan_cycles=other_extra)
    write(out / "comparison.csv", [base, split])
    write(out / "gap.csv", [gap])
    print("Validated eight-tile CPU outputs, physical core assignment, work counts, matching inputs and raw RTL traces.")
    print(f"Device cycles: fused={base['device_cycles']}, paired queue={split['device_cycles']}")
    print(f"Paired minus fused: {extra} = {scan_extra} scan + {other_extra} non-scan cycles")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path, nargs="?", default=HERE / "results")
    parser.add_argument("--paired", type=Path, default=HERE.parent / "factorial_queue_eight/results")
    args = parser.parse_args()
    main(args.out, args.paired)
