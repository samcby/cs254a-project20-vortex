"""Time two builds on the same workload/CPU set, executed concurrently under the current host load."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from pathlib import Path
import subprocess
import sys

from compare_fast import device_lines

HERE = Path(__file__).resolve().parent


def run(case, name, out, cpus):
    folder = out / name
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / f"rtl_{case}_t8.log").exists():
        raise ValueError("Select a fresh output directory for a wall-time comparison")
    timing = folder / f"{case}.time"
    subprocess.run(["/usr/bin/time", "-o", str(timing), "-f", "%e,%U,%S", "taskset", "-c", cpus,
                    sys.executable, str(HERE / "run_rtl.py"), str(folder), "--tiles", "8",
                    "--cases", case, "--jobs", "1", "--observer", "long-observer-" + name], check=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--case", choices=("fused", "w4", "w8"), default="fused")
    p.add_argument("--cpus", default="0-3")
    p.add_argument("--analyze-only", action="store_true", help="compare completed logs and their time records")
    args = p.parse_args()
    out = args.out.resolve()
    names = ("O1", "O1-dpiO3")
    if not args.analyze_only:
        with ThreadPoolExecutor(max_workers=2) as pool:
            jobs = [pool.submit(run, args.case, n, out, args.cpus) for n in names]
            for job in jobs:
                job.result()
    left, right = [device_lines(out / n / f"rtl_{args.case}_t8.log") for n in names]
    assert left == right and left[-1] == "PASSED!"
    rows = []
    for name in names:
        elapsed, user, system = map(float, (out / name / f"{args.case}.time").read_text().strip().split(","))
        rows.append(dict(case=args.case, build=name, wall_seconds=elapsed, user_seconds=user,
                         sys_seconds=system, affinity=args.cpus))
    with (out / f"{args.case}.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(row)
