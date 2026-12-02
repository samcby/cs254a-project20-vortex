"""Validate eight tiles and compare consumer service for two and four working warps."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from eight_heavy56_w4.tile_service import cli


if __name__ == "__main__":
    cli(HERE / "results", (2, 4))
