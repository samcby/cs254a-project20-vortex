"""Relink the two-core RTL driver with passive, bounded output and L2 sampling."""
import os
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "queue_trace"))
from rtl_l2_trace import build


def before(source, marker, addition):
    if source.count(marker) != 1:
        raise ValueError(f"Expected exactly one driver marker: {marker}")
    return source.replace(marker, addition + "\n" + marker)


def instrument(source, header):
    # State belongs to this model instance and is reset for every run() call.
    source = before(source, "  Impl() :", r"""
  struct TileTrace {
    unsigned count = 0, core_mask = 0;
    unsigned long long first = 0, last = 0;
  };
  std::vector<TileTrace> output_tiles_;
  std::vector<unsigned> output_pcs_;
  unsigned long long output_begin_ = 0, output_end_ = 0, scan_cycles_ = 0;
  bool observe_run_ = false;

  void output_request(unsigned core, unsigned addr, unsigned pc) {
    if (addr < output_begin_ || addr >= output_end_) return;
    const unsigned element = (addr - output_begin_) / 4;
    // M x 128 output, row-major FP32, arranged in 64 x 32 tiles.
    const unsigned tile = (element / 128 / 64) * 4 + (element % 128) / 32;
    auto& info = output_tiles_.at(tile);
    if (info.count == 0) info.first = timestamp / 2;
    ++info.count;
    info.last = timestamp / 2;
    info.core_mask |= 1u << core;
    for (auto observed : output_pcs_) {
      if (observed == pc) return;
    }
    output_pcs_.push_back(pc);
    fprintf(stderr, "LONG_Y_PC pc=%08x\n", pc);
  }
""")
    source = before(source, "    // pulse start for one cycle", r"""
    const char* y = std::getenv("P20_OBS_Y");
    const char* count = std::getenv("P20_OBS_TILES");
    if (!y || !count) { fprintf(stderr, "Missing long-stream output bounds\n"); std::abort(); }
    output_begin_ = std::stoull(y);
    const unsigned num_tiles = std::stoul(count);
    if (num_tiles < 8 || num_tiles > 128 || num_tiles % 4 || output_begin_ % 4) std::abort();
    output_tiles_.assign(num_tiles, TileTrace{});
    output_pcs_.clear();
    output_end_ = output_begin_ + num_tiles * 64u * 32u * sizeof(float);
    scan_cycles_ = 0;
    observe_run_ = true;
    fprintf(stderr, "RUN_BEGIN %llu\n", (unsigned long long)(timestamp / 2));
""")
    cluster = "rtlsim_shim__DOT__vortex__DOT__g_clusters__BRA__0__KET____DOT__cluster__DOT__"

    def signal(path):
        name = cluster + path
        if not re.search(r"\s" + re.escape(name) + ";", header):
            raise ValueError(f"Missing generated RTL signal: {name}")
        return "device_->rootp->" + name

    requests = []
    for core in range(2):
        unit = (f"g_sockets__BRA__{core}__KET____DOT__socket__DOT__g_cores__BRA__0__KET____DOT__"
                "core__DOT__execute__DOT__lsu_unit__DOT__")
        lsu = unit + "g_blocks__BRA__0__KET____DOT__lsu_slice__DOT__"
        fire = signal(lsu + "g_missalign__BRA__0__KET____DOT__lsu_req_fire")
        addr = signal(lsu + "full_addr")
        packet_name = (unit + "lane_dispatch__DOT__g_blocks__BRA__0__KET____DOT__buf_out__DOT__"
                       "g_eb2__DOT__stream_buffer__DOT__g_buffer__DOT__data_out_r")
        packet = signal(packet_name)
        if not re.search(r"VlWide<100>/\*3187:0\*/\s+" + re.escape(cluster + packet_name), header):
            raise ValueError("Unexpected LSU packet width")
        # Same pre-rising-edge handshake and packed PC as queue_trace/rtl_core_trace.py.
        # Print every unique PC targeting Y so its store instruction can be checked offline.
        requests.append(f"""
      if ({fire}) {{
        const auto& p = {packet};
        const unsigned pc = ((p[97] >> 12) | (p[98] << 20)) << 2;
        output_request({core}, {addr}[0], pc);
      }}""")
    source = before(source, "    device_->clk = 1;\n    this->eval();",
                    "    if (observe_run_) {" + "".join(requests) + "\n    }")

    states = [signal("l2cache__DOT__g_cache__DOT__cache__DOT__"
                     f"g_banks__BRA__{bank}__KET____DOT__bank__DOT__cache_flush__DOT__state")
              for bank in range(4)]
    scan_union = " || ".join(state + " == 3" for state in states)
    source = before(source, "    this->mem_bus_eval(1);",
                    f"    if (observe_run_ && ({scan_union})) ++scan_cycles_;")
    return before(source, "    if (cout_drainer) cout_drainer->tick(); // final flush", r"""
    observe_run_ = false;
    fprintf(stderr, "RUN_END %llu busy=%u\n", (unsigned long long)(timestamp / 2),
            unsigned(device_->busy));
    fprintf(stderr, "LONG_SCAN cycles=%llu\n", scan_cycles_);
    for (unsigned tile = 0; tile < output_tiles_.size(); ++tile) {
      const auto& t = output_tiles_[tile];
      fprintf(stderr, "LONG_TILE tile=%u count=%u core_mask=%u first=%llu last=%llu\n",
              tile, t.count, t.core_mask, t.first, t.last);
    }
""")


if __name__ == "__main__":
    work = Path(os.environ.get("PROJECT20_WORK_ROOT", Path.home() / "cs254a/project20"))
    print(build(work / "kmu-placement-rtl/vortex", instrument, "long-observer"))
