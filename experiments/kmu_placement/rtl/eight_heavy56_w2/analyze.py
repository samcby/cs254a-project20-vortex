"""Validate and compare two and four working consumer warps on a shared device image."""
import argparse
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from eight_heavy56_w4.analyze import main as compare_widths


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", nargs="?", type=Path, default=HERE/"results")
    parser.add_argument("--old", type=Path, default=HERE.parent/"eight_heavy56_w4/results")
    args = parser.parse_args()
    compare_widths(args.out, args.old, widths=(2, 4), old_mode="w4",
                   app_name="spatial_gemm_eight_heavy56_w2", same_device_as_control=True)
