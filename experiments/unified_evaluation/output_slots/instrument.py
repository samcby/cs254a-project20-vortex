"""Trace actual output barrier arrivals, useful WGMMA issues and end of flush."""
from pathlib import Path
import sys

root = Path(sys.argv[1])


def after(path, anchor, code):
    target = root/path
    source = target.read_text()
    if source.count(anchor) != 1:
        raise ValueError(anchor)
    target.write_text("#include <cstdio>\n" + source.replace(anchor, anchor+"\n"+code))


after("barrier_unit.cpp", "// local barrier handling", r'''
    unsigned number = bar_index % VX_CFG_NUM_BARRIERS;
    if (number >= 4 && number < 8) {
      std::fprintf(stderr, "bar%u %llu %u %u\n", number,
                   (unsigned long long)SimPlatform::instance().cycles(), core_->id(), wid);
    }''')
after("tcu/tcu_unit.cpp","if (!tpuArgs.is_setup_uop) ++perf_stats_.compute_slots;", r'''
          if (!tpuArgs.is_setup_uop)
            std::fprintf(stderr, "tcu %llu %u %u\n",
                         (unsigned long long)SimPlatform::instance().cycles(), core_->id(), wid);''')
after("processor.cpp","this->flush_caches();", r'''
    std::fprintf(stderr, "end %llu 0 0\n",(unsigned long long)SimPlatform::instance().cycles());''')

