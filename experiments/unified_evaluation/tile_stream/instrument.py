"""Observe unique Y stores leaving each LSU and cache flush boundaries."""
from pathlib import Path
import sys

root=Path(sys.argv[1])
def insert(file,old,new):
    path=root/file
    s=path.read_text()
    if s.count(old)!=1:
        raise ValueError(old)
    path.write_text(s.replace(old,new))

insert("lsu_unit.h","void compute_addrs(uint32_t b", """std::vector<uint8_t> output_seen_;
    std::vector<unsigned> tile_words_;
    void compute_addrs(uint32_t b""")
insert("lsu_unit.cpp",'#include "lsu_unit.h"', '#include <cstdio>\n#include <cstdlib>\n#include "lsu_unit.h"')
anchor="core_->lmem_switch(b)->ReqIn.send(lsu_req);"
insert("lsu_unit.cpp",anchor,anchor+r'''
        if (is_write) {
            // The driver supplies the allocated Y range; one measured launch per process.
            static const char* base_env = std::getenv("TILE_Y_ADDR");
            static const char* size_env = std::getenv("TILE_Y_WORDS");
            static const auto base = base_env ? std::strtoull(base_env, nullptr, 10) : 0;
            static const auto words = size_env ? std::strtoull(size_env, nullptr, 10) : 0;
            if (output_seen_.empty()) {
                output_seen_.resize(words);
                tile_words_.resize(words / 2048);
            }
            for (const auto& lane : lane_entries) {
                if (!lane.size || lane.addr < base || lane.addr >= base + 4 * words)
                    continue;
                if (lane.size != 4 || (lane.addr-base) % 4) std::abort();
                const auto word = (lane.addr-base) / 4;
                if (output_seen_.at(word)++) std::abort();
                // N=128, each output tile has 64 rows and 32 columns.
                const auto tile = (word / 128 / 64) * 4 + (word % 128) / 32;
                if (++tile_words_.at(tile) == 2048)
                    std::fprintf(stderr,"OUT %llu %u %u\n",(unsigned long long)SimPlatform::instance().cycles(),
                                 core_->id(),(unsigned)tile);
            }
        }''')
insert("processor.cpp","this->flush_caches();",r'''std::fprintf(stderr,"FLUSH_START %llu\n",(unsigned long long)SimPlatform::instance().cycles());
    this->flush_caches();
    std::fprintf(stderr,"FLUSH_END %llu\n",(unsigned long long)SimPlatform::instance().cycles());''')

