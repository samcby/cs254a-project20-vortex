"""Record C-slot barrier arrivals in the private timing SimX observer."""
import sys
from pathlib import Path

source = Path(sys.argv[1]) / "barrier_unit.cpp"
anchor = "// local barrier handling"
text = source.read_text()
if text.count(anchor) != 1:
    raise ValueError(f"Unexpected barrier implementation in {source}")

# Same event boundary as handoff/instrument.py. The tile and role come from the
# per-warp phase order, so this probe does not depend on device code addresses.
observation = r"""
    if (bar_index % VX_CFG_NUM_BARRIERS == 4 || bar_index % VX_CFG_NUM_BARRIERS == 6) {
      std::fprintf(stderr, "SLOT %llu %u %u %u\n",
                   (unsigned long long)SimPlatform::instance().cycles(), core_->id(),
                   (unsigned)(bar_index % VX_CFG_NUM_BARRIERS), (unsigned)wid);
    }"""
source.write_text("#include <cstdio>\n" + text.replace(anchor, anchor + observation))
