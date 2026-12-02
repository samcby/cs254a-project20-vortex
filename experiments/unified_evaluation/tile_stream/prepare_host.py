"""Extend only the host harness. Preserve the r56 device image and 16-tile inputs."""
import sys
from pathlib import Path

path = Path(sys.argv[1])
source = path.read_text()

def replace(old, new):
    global source
    if source.count(old) != 1:
        raise ValueError(old)
    source = source.replace(old, new)

replace("if (argc != 5)", "if (argc != 6)")
replace("arg.M = 256; arg.N = 128;", """const unsigned count = std::strtoul(argv[5], nullptr, 10);
  if (count < 16 || count > 128 || count % 4 != 0) return 2;
  if (mode != "fused" && mode != "split8") return 2;
  arg.M = 16 * count; arg.N = 128;""")
replace("  for (uint32_t i = 0; i < size_b; ++i)", """  // Keep B identical to the original 16-tile case at every M.
  rng = seed;
  for (unsigned i = 0; i < 256 * arg.K; ++i)
    rng = rng * 1664525u + 1013904223u;
  for (uint32_t i = 0; i < size_b; ++i)""")
replace("  std::fill(output.begin()", """  if (setenv("TILE_Y_ADDR", std::to_string(arg.Y_addr).c_str(), 1) ||
      setenv("TILE_Y_WORDS", std::to_string(size_c).c_str(), 1)) return 2;
  std::fill(output.begin()""")
path.write_text(source)
