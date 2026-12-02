"""Observe LSU acceptance and core commit on every edge of the four-round workload."""

import gzip
import hashlib
import os
from pathlib import Path
import re
import subprocess
import tempfile

import rtl_l2_trace


def instrument(processor, header):
    return add_core_events(rtl_l2_trace.instrument(processor, header), header)


def add_core_events(processor, header):
    processor = processor.replace('#include "Vrtlsim_shim___024root.h"',
                                  '#include "Vrtlsim_shim___024root.h"\n#include "Vrtlsim_shim__Syms.h"')
    sampler = ["""
    {
        const auto cycle = (unsigned long long)(timestamp / 2);
        auto bits = [](const auto& word, unsigned off, unsigned width) -> uint32_t {
            uint64_t a = word[off / 32];
            if ((off % 32) + width > 32)
                a |= uint64_t(word[off / 32 + 1]) << 32;
            return (a >> (off % 32)) & (UINT32_MAX >> (32 - width));
        };
    """]
    for core in range(2):
        path = (f'rtlsim_shim__DOT__vortex__DOT__g_clusters__BRA__0__KET____DOT__cluster__DOT__'
                f'g_sockets__BRA__{core}__KET____DOT__socket__DOT__g_cores__BRA__0__KET____DOT__core__DOT__')
        def field(name):
            name = path + name
            assert re.search(r'\s' + re.escape(name) + ';', header), name
            return 'device_->rootp->' + name

        block = 'execute__DOT__lsu_unit__DOT__'
        slice_path = block + 'g_blocks__BRA__0__KET____DOT__lsu_slice__DOT__'
        dispatch = (block + 'lane_dispatch__DOT__g_blocks__BRA__0__KET____DOT__buf_out__DOT__g_eb2__DOT__'
                    'stream_buffer__DOT__g_buffer__DOT__data_out_r')
        fire = field(slice_path + 'g_missalign__BRA__0__KET____DOT__lsu_req_fire')
        # VX_lane_dispatch output is lsu_execute_t (3188 bits). Its leading
        # fields before PC occupy 42 bits: UUID=1, wid=3, CTA=3, mask=32,
        # packet=1, sop=1, eop=1. All PCs below are expanded from word addresses.
        assert re.search(r'VlWide<100>/\*3187:0\*/\s+' + re.escape(path + dispatch), header)
        sampler.append(fr"""
        if ({fire}) {{
            const unsigned pc = bits({field(dispatch)}, 3116, 30) << 2;
            fprintf(stderr, "CORE event=lsu cycle=%llu core={core} pc=%08x addr=%08x rhs=%u\n",
                    cycle, pc, unsigned({field(slice_path + 'full_addr')}[0]),
                    unsigned({field(slice_path + 'mem_req_data')}[0]));
        }}
        """)
        for slot in range(4):
            ref = (f'device_->rootp->vlSymsp->TOP__{path}issue__DOT__g_slices__BRA__{slot}__KET__'
                   '__DOT__issue_slice__DOT__operands__DOT__g_collectors__BRA__0__KET____DOT__opc_writeback_if')
            valid = field('commit__DOT__committed_warps')
            # writeback_t (VX_gpu_pkg): EOP/SOP, 32 lanes x 32 data bits,
            # 32 x 4 byte enables, rd (6), wr_xregs (2), wb (1), PC (30).
            sampler.append(fr"""
            if (({valid} >> {slot}) & 1) {{
                const auto& wb = {ref}.data;
                fprintf(stderr, "CORE event=commit cycle=%llu core={core} slot={slot} pc=%08x lane0=%u mask=%08x wb=%u\n",
                        cycle, bits(wb, 1163, 30) << 2, bits(wb, 2, 32), bits(wb, 1193, 32), bits(wb, 1162, 1));
            }}
            """)
    sampler.append("}")
    marker = "    device_->clk = 1;\n    this->eval();"
    assert processor.count(marker) == 1
    return processor.replace(marker, "\n".join(sampler) + "\n" + marker)


def main():
    here = Path(__file__).resolve().parent
    work = Path(os.environ.get("PROJECT20_WORK_ROOT", Path.home() / "cs254a/project20"))
    src = work / "kmu-placement-rtl/vortex"
    app = work / "kmu-placement-rtl/queue-four-rounds/warp_tile_queue"
    expected = (here.parent / "results/queue_control/short_images.sha256").read_text()
    for line in expected.splitlines():
        digest, name = line.split()
        assert hashlib.sha256((app / name).read_bytes()).hexdigest() == digest
    runtime = rtl_l2_trace.build(src, instrument, "queue-core-observer")
    env = dict(os.environ, VORTEX_DRIVER="rtlsim", LD_LIBRARY_PATH=str(runtime) + ":" + os.getenv("LD_LIBRARY_PATH", ""))
    for name in ("SIMX_FUNCTIONAL", "VORTEX_PROFILING"):
        env.pop(name, None)
    results = here / "results"
    results.mkdir(exist_ok=True)
    with tempfile.TemporaryFile() as stream:
        run = subprocess.run(["timeout", "360", "stdbuf", "-oL", "-eL", "./warp_tile_queue", "2", "0", "1", "32"],
                             stdout=stream, stderr=subprocess.STDOUT, env=env, cwd=app)
        stream.seek(0)
        log = stream.read()
    with gzip.open(results / "rtl_core.log.gz", "wb") as out:
        out.write(log)
    summary = [s for s in log.decode(errors="replace").splitlines() if not s.startswith(("CORE ", "L2_AMO "))]
    (results / "rtl_core_host.log").write_text("\n".join(summary + [f"exit_code={run.returncode}"]) + "\n")
    print("\n".join(summary), flush=True)
    run.check_returncode()


if __name__ == "__main__":
    main()
