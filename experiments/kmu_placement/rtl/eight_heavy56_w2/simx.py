"""Check the two- and four-warp runs using the timing SimX model."""
import argparse
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from eight_heavy56_w4.simx import main

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path, nargs="?", default=HERE/"results")
    main(parser.parse_args().out.resolve(), app_name="spatial_gemm_eight_heavy56_w2", widths=(2, 4))
