"""Attach same-clock input and compute events to the read-only output-slot overlay."""
import sys
from pathlib import Path

root = Path(sys.argv[1])


def hook(file, anchor, statement, count=1):
    path = root / file
    src = path.read_text()
    if src.count(anchor) != count:
        raise ValueError(f"{file}: {anchor}")
    path.write_text("#include <cstdio>\n" + src.replace(anchor, anchor + "\n" + statement))


def event(kind, core, detail):
    return (f'std::fprintf(stderr, "{kind} %llu %u %u\\n", '
            f'(unsigned long long)SimPlatform::instance().cycles(), {core}, (unsigned)({detail}));')


hook("barrier_unit.cpp","// local barrier handling",
     'if (bar_index % VX_CFG_NUM_BARRIERS < 4) ' +
     event("arr", "core_->id()", "8 * (bar_index % VX_CFG_NUM_BARRIERS) + wid"))
hook("barrier_unit.cpp", "// reset barrier and advance phase",
     'if (bar_index % VX_CFG_NUM_BARRIERS < 4) ' +
     event("open","core_->id()","bar_index % VX_CFG_NUM_BARRIERS"),2)
hook("barrier_unit.cpp","--barrier.events;",
     event("notify","core_->id()","bar_index % VX_CFG_NUM_BARRIERS"))
for anchor,kind in (("w.issue_cycle = cycle_;","start"),("++perf_stats_.transfers;","finish")):
    hook("dxa/dxa_core.cpp",anchor,event(kind,"w.req.core->id()","(w.req.bar_id >> 8) & 1u"))
hook("tcu/tcu_unit.cpp","&& !exec_done_.at(b) && !((wgmma_ready >> b) & 1u)) {",
     event("tbuf_wait","core_->id()","trace->wid"))

