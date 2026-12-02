"""Measure the three matched consumer configurations using independent RTL processes."""
import argparse
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from eight_heavy56_ilp.simx import APP, CASES
from eight_heavy56_w4.run_rtl import main

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path, nargs="?", default=HERE/"results")
    p.add_argument("--jobs", type=int, choices=(1,2,3), default=3)
    p.add_argument("--timeout", type=int, default=7200, help="wall seconds per independent run")
    args = p.parse_args()
    if args.timeout < 1:
        p.error("timeout must be positive")
    main(args, app_name=APP, cases=CASES)
