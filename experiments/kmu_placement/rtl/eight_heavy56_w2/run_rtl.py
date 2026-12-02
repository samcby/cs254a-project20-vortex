"""Run two and four active consumer warps on the common 256-thread CTA."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from eight_heavy56_w4.run_rtl import main, parse_args

if __name__ == "__main__":
    main(parse_args(HERE, (2, 4), __doc__), app_name="spatial_gemm_eight_heavy56_w2")
