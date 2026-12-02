"""Check every device result and timestamp between the two host compilation levels."""
import argparse
import csv
from pathlib import Path

HERE = Path(__file__).resolve().parent


def device_lines(path):
    return [line for line in path.read_text().splitlines()
            if not line.startswith(("[VXDRV]", "INPUT observer_sha256="))]


def compare(reference, optimized):
    rows = []
    for case in ("fused", "w4", "w8"):
        name = f"rtl_{case}_t8.log"
        old = device_lines(reference / name)
        new = device_lines(optimized / name)
        assert new == old and new[-1] == "PASSED!", case
        begin, = (int(line.split()[1]) for line in new if line.startswith("RUN_BEGIN "))
        end, = (int(line.split()[1]) for line in new if line.startswith("RUN_END ") and line.endswith("busy=0"))
        scans, = (int(line.split("=")[1]) for line in new if line.startswith("LONG_SCAN "))
        tiles = [line for line in new if line.startswith("LONG_TILE ")]
        assert len(tiles) == 8
        rows.append(dict(case=case, launch_cycles=end - begin, scan_cycles=scans,
                         matching_tile_records=len(tiles), matching_lines=len(new)))
    with (optimized / "equivalence.csv").open("w", newline="") as stream:
        table = csv.DictWriter(stream, fieldnames=rows[0].keys())
        table.writeheader()
        table.writerows(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reference", type=Path)
    p.add_argument("optimized", type=Path)
    args = p.parse_args()
    compare(args.reference, args.optimized)
