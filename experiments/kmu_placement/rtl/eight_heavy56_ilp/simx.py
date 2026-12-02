"""Run two ILP widths and the four-warp control using the same timing SimX image."""
import argparse
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from eight_heavy56_w4.simx import main

APP = "spatial_gemm_eight_heavy56_ilp"
CASES = ((2, 4), (2, 8), (4, 4))

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path, nargs="?", default=HERE/"results")
    main(parser.parse_args().out.resolve(), app_name=APP, cases=CASES)
