"""Combine the eight-, four- and two-warp runs and compare the repeated control traces."""
import argparse
import csv
import gzip
import hashlib
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from factorial_eight_fused.analyze import input_hashes, unique
from gemm_trace.core_overlap import write_rows


def table(path, mode):
    with path.open(newline="") as stream:
        return [r for r in csv.DictReader(stream) if r["mapping"] == mode]


def device_trace(path):
    """Hash the recorded device events, skipping host wall-clock watchdog messages."""
    digest = hashlib.sha256()
    with gzip.open(path, "rb") as stream:
        first = next(line for line in stream if line.startswith(b"RUN_BEGIN "))
        digest.update(first)
        count = 1
        for line in stream:
            if line.startswith(b"[VXDRV]"):
                continue
            assert line.startswith((b"CORE ", b"ACTIVE ", b"FENCE ", b"SCAN ", b"L2_AMO ", b"RUN_END "))
            count += 1
            digest.update(line)
            if line.startswith(b"RUN_END "):
                assert line.rstrip().endswith(b"busy=0")
                return count, digest.hexdigest()
    raise ValueError(f"Missing idle edge in {path}")


def summarize(folder, warps):
    mode = f"w{warps}"
    summary, = table(folder/"summary.csv", mode)
    tiles = table(folder/"tile_service.csv", mode)
    phases = table(folder/"pair_progress.csv", mode)
    assert len(tiles) == int(summary["tiles"]) == 8 and len(phases) == 5
    wall = int(summary["device_cycles"])
    scan = int(summary["any_l2_scan_cycles"])
    service = sum(int(r["consumer_window_non_scan"]) for r in tiles)
    outside = wall - scan - service
    assert 0 <= outside and wall == sum(int(r["cycles"]) for r in phases)
    assert scan == sum(int(r["scan_cycles"]) for r in phases)
    assert 32*sum(int(r["warp_fma_commits"]) for r in tiles) == int(summary["fma_core1"]) == 917504
    assert int(summary["block_threads"]) == 256
    count, signature = device_trace(folder/f"core_{mode}.log.gz")
    new_row = dict(post_warps=warps, rtl_cycles=wall, scan_cycles=scan,
                   consumer_non_scan_cycles=service, other_non_scan_cycles=outside,
                   producer_slot_wait_cycles=int(summary["wait0"]), final_drain_cycles=int(phases[-1]["cycles"]),
                   simx_host_mcycle=int(summary["simx_host_mcycle"]), device_trace_lines=count,
                   device_trace_sha256=signature)
    lines = (folder/f"rtl_{mode}.log").read_text().splitlines()
    hashes = input_hashes(lines)
    identity = tuple(hashes[k] for k in ("kernel_sha256", "observer_sha256", "config_sha256"))
    identity += (unique(lines, "CONFIGS:"), unique(lines, "ADDR "), summary["output_hash"])
    return new_row, identity


def main(out, previous):
    old8, hardware = summarize(previous, 8)
    old4, control_id = summarize(previous, 4)
    four, four_id = summarize(out, 4)
    two, two_id = summarize(out, 2)
    assert hardware == control_id == four_id == two_id
    print("Repeated four-warp control:", "identical" if old4 == four else "different",
          f"({old4['rtl_cycles']:,} and {four['rtl_cycles']:,} cycles).")
    print("Old and new four-warp device trace:", old4["device_trace_sha256"], four["device_trace_sha256"])
    write_rows(out/"width_sweep.csv", [old8, four, two])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", nargs="?", type=Path, default=HERE/"results")
    p.add_argument("--previous", type=Path, default=HERE.parent/"eight_heavy56_w4/results")
    args = p.parse_args()
    main(args.out, args.previous)
