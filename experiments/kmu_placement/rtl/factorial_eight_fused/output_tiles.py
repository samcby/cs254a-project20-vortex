"""Trace the final Y stores of both mappings to the same eight output tiles."""
import argparse
from collections import defaultdict
import csv
import gzip
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from batched_publish.slot_reuse import fields
from factorial_queue_eight.verify_simx import reference_bits
from gemm_trace.core_overlap import write_rows


def tile_stores(trace, fused, store_pcs, expected):
    launch = idle = None
    stores = []
    with gzip.open(trace, "rt") as stream:
        for line in stream:
            if line.startswith("RUN_BEGIN "):
                launch = int(line.split()[1])
            elif line.startswith("RUN_END "):
                idle = int(line.split()[1])
            elif line.startswith("CORE event=lsu "):
                e = fields(line)
                core = int(e["core"])
                # All floating-point stores on the consumer write Y. In fused
                # execution both cores write Y directly from the accumulator.
                if e["pc"] in store_pcs and (fused or core == 1):
                    stores.append((int(e["cycle"]), core, int(e["addr"], 16), int(e["rhs"])))
    assert launch is not None and idle is not None and len(stores) == 8*64
    base = min(address for _, _, address, _ in stores)
    assert base % 128 == 0
    writes = defaultdict(list)
    for tick, core, address, value in stores:
        assert launch <= tick < idle and (address-base) % 4 == 0
        index = (address-base)//4
        assert 0 <= index < 128*128 and value == expected[index], (trace.name, tick, address, value)
        row, col = divmod(index, 128)
        tile = row//64*4 + col//32
        assert core == (tile % 2 if fused else 1)
        writes[tile].append((tick-launch, core, row % 64, col % 32))
    # A store instruction emits one handshake with its lane-0 address. Each
    # kernel has a different instruction-to-element layout for the same tile.
    offsets = ({(r,c) for r in range(0,64,8) for c in range(0,32,4)}
               if fused else {(r,0) for r in range(64)})
    rows = []
    for tile in range(8):
        events = writes[tile]
        assert len(events) == 64 and {(r,c) for _,_,r,c in events} == offsets
        rows.append(dict(mapping="fused" if fused else "cross_core_pp", tile=tile, output_core=events[0][1],
                         simd_store_handshakes=len(events), first_store=events[0][0], last_store=events[-1][0]))
    return base, idle-launch, rows


def main(out, pp):
    with (pp/"core_instructions.csv").open(newline="") as stream:
        pcs = {r["pc"] for r in csv.DictReader(stream) if r["mnemonic"] == "fsw"}
    expected = [0 if word >> 31 else word for word in reference_bits()]
    all_rows, bases = [], []
    for trace, fused in ((out/"core_fused.log.gz", True), (pp/"core_pp.log.gz", False)):
        base, cycles, rows = tile_stores(trace, fused, pcs, expected)
        all_rows.extend(rows)
        bases.append(base)
        last = max(r["last_store"] for r in rows)
        print(f"{rows[0]['mapping']}: first tile's last store {min(r['last_store'] for r in rows):,}, "
              f"last tile's last store {last:,}, then {cycles-last:,} cycles to idle")
    assert bases[0] == bases[1]
    write_rows(out/"output_tiles.csv", all_rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", nargs="?", type=Path, default=HERE/"results")
    p.add_argument("--pp", type=Path, default=HERE.parent/"factorial_queue_eight/results")
    args = p.parse_args()
    main(args.out, args.pp)
