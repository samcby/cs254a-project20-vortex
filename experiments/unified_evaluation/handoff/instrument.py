"""Read-only probes for the hash-checked unified_eval binary, on the SimX clock."""
import sys
from pathlib import Path

root = Path(sys.argv[1])


def insert(file, anchor, observation):
    path = root / file
    source = path.read_text()
    if source.count(anchor) != 1:
        raise ValueError(f"Unexpected {file}: {anchor}")
    path.write_text("#include <cstdio>\n" + source.replace(anchor, anchor + "\n" + observation))


def emit(kind, core, warp):
    return (f'std::fprintf(stderr, "{kind} %llu %u %u\\n", '
            f'(unsigned long long)SimPlatform::instance().cycles(), {core}, {warp});')


# Record a barrier on actual arrival, including all four producer ranks and the consumer.
insert("barrier_unit.cpp", "// local barrier handling", """
    if (bar_index %% VX_CFG_NUM_BARRIERS == 4) {
      %s
    } else if (bar_index %% VX_CFG_NUM_BARRIERS == 6) {
      %s
    }""" % (emit("ready", "core_->id()", "wid"), emit("free", "core_->id()", "wid")))

# These static PCs identify the first C read and the last unrolled Y store,
# each reached 16 times by the consumer per output. Fusion has 4 warps, each
# reaches its first activation and last output store once per output.
insert("core.cpp", "last_issue_.at(wid) = SimPlatform::instance().cycles();", """
          if (trace->PC == 0x8000119c || trace->PC == 0x80000154) {
            %s
          }
          if (trace->PC == 0x80001228 || trace->PC == 0x80000220) {
            %s
          }""" % (emit("begin", "simobject_->id()", "wid"), emit("store_issue", "simobject_->id()", "wid")))
insert("lsu_unit.cpp", "core_->lmem_switch(b)->ReqIn.send(lsu_req);", """
        if (trace->PC == 0x80001228 || trace->PC == 0x80000220) {
          %s
        }""" % emit("store_send", "core_->id()", "trace->wid"))
insert("tcu/tcu_unit.cpp", "if (!tpuArgs.is_setup_uop) ++perf_stats_.compute_slots;",
       "          if (!tpuArgs.is_setup_uop) " + emit("tcu", "core_->id()", "wid"))
insert("processor.cpp", "this->flush_caches();", "    " + emit("flush_end", "0u", "0u"))

