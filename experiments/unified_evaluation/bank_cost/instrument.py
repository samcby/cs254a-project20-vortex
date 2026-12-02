"""Trace DMA row arbitration. Optional local read port experiments retain DXA priority."""
from pathlib import Path
import sys

root = Path(sys.argv[1])


def change(name, before, after):
    path = root / name
    src = path.read_text()
    if src.count(before) != 1:
        raise ValueError(f"{name}: {before}")
    path.write_text(src.replace(before,after))


change("mem/local_mem.h", "uint32_t dma_clients;", "uint32_t trace_core;\n    uint32_t dma_clients;")
change("core.cpp","      VX_CFG_EXT_DXA_ENABLED + VX_CFG_TCU_WGMMA_ENABLED",
       "      simobject_->id(),\n      VX_CFG_EXT_DXA_ENABLED + VX_CFG_TCU_WGMMA_ENABLED")
path = "mem/local_mem.cpp"
change(path,'#include "local_mem.h"', '#include <cstdio>\n#include <cstdlib>\n#include "local_mem.h"')
change(path, "uint64_t dma_tick() {", r'''// The address mask is distinct from the all-bank occupancy of a granted DMA read.
    uint64_t head_mask(uint32_t client) {
        uint64_t mask = 0;
        for (unsigned p = 0; p < DMA_PORTS; ++p) {
            auto& in = simobject_->DmaInputs.at(client * DMA_PORTS + p);
            if (in.empty()) continue;
            const auto& r = in.peek();
            uint64_t line = to_local_addr(r.addr) & ~uint64_t(VX_CFG_MEM_BLOCK_SIZE - 1);
            for (unsigned b = 0; b < VX_CFG_MEM_BLOCK_SIZE; ++b) {
                if (!r.is_write() || ((r.byteen >> b) & 1)) {
                    mask |= 1ull << (((line + b) / config_.line_size) & ((1u << config_.B)-1));
                }
            }
        }
        return mask;
    }

    uint64_t dma_tick() {
        uint64_t occupied = 0;
        uint64_t dx = 0, tc = 0;
        auto now = SimPlatform::instance().cycles();
        static const int mode = std::getenv("BANK_MODE") ? std::atoi(std::getenv("BANK_MODE")) : 0;
        static const uint64_t trigger = std::getenv("BANK_TRIGGER") ? std::strtoull(std::getenv("BANK_TRIGGER"), nullptr, 10) : 0;
        bool watch = config_.trace_core == 0;
        bool active = watch && now >= trigger && mode;
        if (watch) {
            dx = head_mask(0);
            tc = head_mask(1);
        }''')
change(path, "if (!rsp_ready) {\n\t\t\t\treturn 0;", r'''if (!rsp_ready) {
                if (watch) std::fprintf(stderr,"bank_rsp %llu %u\n",(unsigned long long)now,c);
                return occupied;''')
change(path, "return banks;\n\t\t}\n\t\treturn 0;",r'''occupied |= banks;
            if (watch && c == 0) {
                bool dual = tc && active && (mode == 2 || !(dx & tc));
                std::fprintf(stderr,"bank_dx %llu %llx %llx\n",(unsigned long long)now,
                             (unsigned long long)dx,(unsigned long long)tc);
                if (dual) continue;
            } else if (watch) {
                std::fprintf(stderr,"bank_tc %llu %llx\n",(unsigned long long)now,(unsigned long long)tc);
            }
            return occupied;
        }
        return occupied;''')
# Only collect step-boundary and operand-not-ready events on core 0.
change("tcu/tcu_unit.cpp","if (!tpuArgs.is_setup_uop) ++perf_stats_.compute_slots;",
       r'''if (!tpuArgs.is_setup_uop) {
            ++perf_stats_.compute_slots;
            if (core_->id() == 0) std::fprintf(stderr,"issue %llu %u\n",(unsigned long long)now,wid);
          }''')
change("tcu/tcu_unit.cpp","&& !exec_done_.at(b) && !((wgmma_ready >> b) & 1u)) {",
       r'''&& !exec_done_.at(b) && !((wgmma_ready >> b) & 1u)) {
          if (core_->id() == 0) std::fprintf(stderr,"wait %llu %u\n",(unsigned long long)now,trace->wid);''')

