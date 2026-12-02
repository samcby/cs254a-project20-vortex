"""Relink the pinned two-core Verilated model with passive core-1 FMA probes."""
import os
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from factorial_queue.prepare_observer import instrument as add_reference_probes
from eight_heavy56_fma_trace.front_end import add_frontend
from rtl_l2_trace import build


def instrument(processor, header):
    processor = add_reference_probes(processor, header)
    core = ("rtlsim_shim__DOT__vortex__DOT__g_clusters__BRA__0__KET____DOT__cluster__DOT__"
            "g_sockets__BRA__1__KET____DOT__socket__DOT__g_cores__BRA__0__KET____DOT__core__DOT__")

    def signal(name, width):
        name = core + name
        assert re.search(r"/\*" + re.escape(f"{width-1}:0") + r"\*/\s+" + re.escape(name) + ";", header), name
        return "device_->rootp->" + name

    def interface(name):
        return "device_->rootp->vlSymsp->TOP__" + core + name

    marker = "    device_->clk = 1;\n    this->eval();"
    assert processor.count(marker) == 1
    out = [r"""
    {
        const auto cycle = (unsigned long long)(timestamp / 2);
        // These are the executed FMADD.S PCs of the two consumer loops in the
        // pinned eight_heavy56_ilp image. Skip the loop decrement and branch.
        auto watched = [](unsigned pc) {
            return (pc >= 0x800006e0 && pc <= 0x80000700 && pc != 0x800006fc) ||
                   (pc >= 0x80000e08 && pc <= 0x80000e18 && pc != 0x80000e14);
        };
        auto bits = [](const auto& word, unsigned off, unsigned width) -> uint32_t {
            uint64_t a = word[off/32];
            if (off%32 + width > 32) a |= uint64_t(word[off/32+1]) << 32;
            return (a >> (off%32)) & (UINT32_MAX >> (32-width));
        };
    """]
    for slot in range(4):
        base = f"issue__DOT__g_slices__BRA__{slot}__KET____DOT__issue_slice__DOT__"
        sb = base+"scoreboard__DOT__"
        output = "out_buf__DOT__g_eb2__DOT__stream_buffer__DOT__g_buffer__DOT__"
        opc = base+"operands__DOT__g_collectors__BRA__0__KET____DOT__opc_unit__DOT__"
        wb_if = interface(base+"operands__DOT__g_collectors__BRA__0__KET____DOT__opc_writeback_if")
        for wis in range(2):
            stage = sb+f"g_stanging_bufs__BRA__{wis}__KET____DOT__stanging_buf__DOT__g_register__DOT__"
            score = sb+f"g_scoreboard__BRA__{wis}__KET____DOT__"
            # VX_pipe_buffer.data[0] is the register input. The stage that
            # supplies this cycle's stg_xregs_mask and staging_fire is Q.
            reg = stage+"g_pipe_regs__BRA__0__KET____DOT__pipe_register__DOT__g_pipe__DOT__g_partial_reset__DOT__"
            data = signal(reg+"pipe_free", 141)
            present = signal(reg+"pipe_rst", 1)
            # In ibuffer_t the high fields are UUID(1), WID(3), CTA(3),
            # thread mask(32), PC(30). Word-addressed PC occupies [101:72].
            out.append(fr"""
        if ({present}) {{
            const auto& packet = {data};
            const unsigned pc = bits(packet, 72, 30) << 2;
            if (watched(pc)) {{
                const unsigned wid = bits(packet, 137, 3);
                if (wid != {wis*4+slot}) std::abort();
                const uint64_t held = {signal(score+"inuse_regs",64)};
                const uint64_t mask = {signal(score+"stg_regs_mask",64)};
                const unsigned xheld = {signal(score+"inuse_xregs",2)};
                const unsigned xmask = {signal(score+"stg_xregs_mask",2)};
                if (xmask != 3u) std::abort(); // FMADD.S uses dynamic frm and writes fflags
                const bool wb_fire = {signal(score+"writeback_fire",1)};
                const auto& wb = {wb_if}.data;
                uint64_t after = held;
                if (wb_fire && bits(wb,1162,1)) after &= ~(uint64_t(1) << bits(wb,1154,6));
                fprintf(stderr, "FMA stage=head cycle=%llu core=1 wid=%u slot={slot} pc=%08x eligible=%u hazard=%u gafterwb=%u credit=%u fire=%u xbusy=%u xmask=%u xheld=%u xafterwb=%u wbpc=%08x wb_xwr=%u\n",
                        cycle, wid, pc, unsigned({signal(score+"operands_ready_r",1)}),
                        unsigned(bool(held&mask)), unsigned(bool(after&mask)),
                        unsigned({signal(score+"stg_goingfull",1)}), unsigned({signal(score+"staging_fire",1)}),
                        xheld & xmask, xmask, xheld, unsigned({signal(score+"wb_inuse_xregs",2)}) & xmask,
                        wb_fire ? bits(wb,1163,30) << 2 : 0u, wb_fire ? bits(wb,1160,2) : 0u);
            }}
        }}
            """)
        # WIDTH 135 scoreboard_t: UUID(1), WIS(1), CTA(3), mask(32), PC(30).
        # This interface's data is declared in struct order, including UUID/WIS.
        out.append(fr"""
        if ({signal(sb+output+"valid_out_r",1)}) {{
            const auto& packet = {interface(base+"scoreboard_if")}.data;
            const unsigned pc = bits(packet,68,30) << 2;
            if (watched(pc))
                fprintf(stderr, "FMA stage=collector cycle=%llu core=1 wid=%u slot={slot} pc=%08x collision=%u fire=%u\n",
                        cycle, bits(packet,133,1)*4+{slot}, pc, unsigned({signal(opc+"has_collision",1)}),
                        unsigned({signal(sb+output+"flow_out",1)}));
        }}
        if ({signal(base+"dispatcher__DOT__operands_if_fire",1)}) {{
            // WIDTH 3189 operands_t: UUID(1), WIS(1), CTA(3), SID(1), mask(32), PC.
            const auto& packet = {interface(base+"operands__DOT__per_opc_operands_if__BRA__0__KET__")}.data;
            const unsigned pc = bits(packet,3121,30) << 2;
            if (watched(pc))
                fprintf(stderr, "FMA stage=dispatch cycle=%llu core=1 wid=%u slot={slot} pc=%08x\n",
                        cycle, bits(packet,3187,1)*4+{slot}, pc);
        }}
        """)

    fpu = "execute__DOT__fpu_unit__DOT__"
    buf = (fpu+"lane_dispatch__DOT__g_blocks__BRA__0__KET____DOT__buf_out__DOT__"
           "g_eb2__DOT__stream_buffer__DOT__g_buffer__DOT__")
    out.append(fr"""
        if ({signal(buf+"valid_out_r",1)}) {{
            // WIDTH 3188 fpu_execute_t: same execute header layout as the LSU.
            const auto& packet = {signal(buf+"data_out_r",3188)};
            const unsigned pc = bits(packet,3116,30) << 2;
            if (watched(pc)) {{
                const unsigned wid = bits(packet,3184,3);
                fprintf(stderr, "FMA stage=fpu cycle=%llu core=1 wid=%u slot=%u pc=%08x fire=%u\n",
                        cycle, wid, wid%4, pc, unsigned({signal(fpu+"g_blocks__BRA__0__KET____DOT__execute_fire",1)}));
            }}
        }}
    }}
    """)
    return add_frontend(processor.replace(marker, "\n".join(out)+"\n"+marker), header)


if __name__ == "__main__":
    work = Path(os.environ.get("PROJECT20_WORK_ROOT", Path.home()/"cs254a/project20"))
    print(build(work/"kmu-placement-rtl/vortex", instrument, "fma-pipeline-observer"))
