"""Check the historical image's SimX/RTL runs, and summarize timing by size and tile."""
import argparse
import csv
import gzip
from pathlib import Path
import re

from run import ARCHIVE, HERE, SHA, host_validation


def row(lines, tag):
    line, = [s for s in lines if s.startswith(tag + " ")]
    return dict(p.split("=", 1) for p in line.split()[1:])


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def compare(out, sizes, rtl_dir):
    with gzip.open(out/"kernel.dump.gz", "rt") as stream:
        ops = dict(re.findall(r"^([0-9a-fA-F]+):\s+[0-9a-f]+\s+(\S+)", stream.read(), re.M))
    summary, metrics, tiles = [], [], []
    hardware_inputs = set()
    for n in sorted(sizes):
        timings = {}
        simx = {}
        result_hashes = set()
        for mode in ("fused", "split8"):
            prefix = f"n{n}_s1_{mode}"
            lines = (rtl_dir/f"{prefix}_rtl.log").read_text().splitlines()
            prior = (ARCHIVE/f"{prefix}_stock.log").read_text().splitlines()
            rerun = (out/f"{prefix}_simx.log").read_text().splitlines()
            if not host_validation(lines) == host_validation(prior) == host_validation(rerun):
                raise ValueError(prefix + ": CPU results or placement differ")
            for tag in ("STAGE", "BALANCE"):
                assert row(prior, tag) == row(rerun, tag)
            hashes = dict(s.split()[1].split("=") for s in lines if s.startswith("INPUT "))
            assert hashes["kernel_sha256"] == SHA
            hardware_inputs.add(tuple(sorted(hashes.items())))
            result = row(lines, "VERIFY")
            result_hashes.add(result["hash"])
            assert result["mode"] == mode and (int(result["core0"]), int(result["core1"])) == (0, 1)
            assert int(result["tiles0"]) == int(result["tiles1"]) == (n if mode == "split8" else n//2)
            assert not any(int(result[e]) for e in ("errors", "raw_errors", "pack_errors", "slot_errors", "flag_errors"))
            begin, = [int(s.split()[1]) for s in lines if s.startswith("RUN_BEGIN ")]
            end, = [int(s.split()[1]) for s in lines if s.startswith("RUN_END ") and s.endswith("busy=0")]
            cycles = end - begin
            scan = int(row(lines, "LONG_SCAN")["cycles"])
            assert 0 <= scan <= cycles
            pcs = {s.split("=")[-1] for s in lines if s.startswith("LONG_Y_PC ")}
            assert pcs and all(ops[pc] in ("fsw", "sw") for pc in pcs), (prefix, pcs)
            # The device image is the same. Tensor instruction counts are invariant across backends.
            rstage, sstage = row(lines, "STAGE"), row(prior, "STAGE")
            assert rstage["tcu0"] == sstage["tcu0"] and rstage["tcu1"] == sstage["tcu1"]
            done = []
            for i, s in enumerate(line for line in lines if line.startswith("LONG_TILE ")):
                entry = dict(p.split("=") for p in s.split()[1:])
                first, last = int(entry["first"])-begin, int(entry["last"])-begin
                core = 1 if mode == "split8" else i%2
                assert (int(entry["tile"]), int(entry["count"]), int(entry["core_mask"])) == (i, 64, 1<<core)
                assert 0 <= first <= last < cycles
                done.append(last)
                tiles.append(dict(tiles=n, mode=mode, tile=i, core=core, stores=64,
                                  first_output_request=first, last_output_request=last))
            assert len(done) == n
            cycles_simx = int(sstage["cycles"])
            timings[mode], simx[mode] = cycles, cycles_simx
            metrics.append(dict(tiles=n, mode=mode, hash=result["hash"], device_cycles=cycles,
                                l2_scan_cycles=scan, non_scan_cycles=cycles-scan,
                                first_tile_last_store=min(done), final_tile_last_store=max(done),
                                last_request_to_idle=cycles-max(done), simx_cycles=cycles_simx,
                                y_store_pcs=" ".join(sorted(pcs))))
        assert len(result_hashes) == 1
        summary.append(dict(tiles=n, rtl_fused=timings["fused"], rtl_split=timings["split8"],
                            simx_fused=simx["fused"], simx_split=simx["split8"],
                            rtl_difference=timings["split8"]-timings["fused"],
                            simx_difference=simx["split8"]-simx["fused"]))
    assert len(hardware_inputs) == 1
    write_csv(out/"comparison.csv", summary)
    write_csv(out/"metrics.csv", metrics)
    write_csv(out/"tile_events.csv", tiles)
    for r in summary:
        print(r)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=HERE/"results")
    p.add_argument("--rtl-dir", type=Path, help="Directory with accepted logs from one RTL model build")
    p.add_argument("--tiles", nargs="+", type=int, default=[64, 92, 96, 128])
    args = p.parse_args()
    compare(args.out, args.tiles, args.rtl_dir or args.out/"rtl")
