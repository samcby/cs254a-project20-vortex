"""Tap core 1 scheduling and the non-RVC instruction fetch path in the linked DUT."""
import re


def add_frontend(processor, header):
    base = ("rtlsim_shim__DOT__vortex__DOT__g_clusters__BRA__0__KET____DOT__cluster__DOT__"
            "g_sockets__BRA__1__KET____DOT__socket__DOT__g_cores__BRA__0__KET____DOT__core__DOT__")
    def sig(name, width):
        full = base + name
        assert re.search(re.escape(width) + r"\s+" + re.escape(full) + ";", header), name
        return "device_->rootp->" + full

    eb = "__DOT__g_eb2__DOT__stream_buffer__DOT__g_buffer__DOT__"
    sched = "scheduler__DOT__out_buf" + eb
    req = "fetch__DOT__req_buf" + eb
    schedule = sig(sched+"fire_in", "/*0:0*/")
    packet = sig("scheduler__DOT____Vcellinp__out_buf__data_in", "/*68:0*/")
    enqueue = sig(req+"fire_in", "/*0:0*/")
    enq_packet = sig("fetch__DOT____Vcellinp__req_buf__data_in", "/*33:0*/")
    valid = sig(req+"valid_out_r", "/*0:0*/")
    flow = sig(req+"flow_out", "/*0:0*/")
    ic_packet = sig(req+"data_out_r", "/*33:0*/")
    feedback = sig("decode__DOT__decode_sched_valid_r", "/*0:0*/")
    unlock = sig("decode__DOT__decode_sched_unlock_r", "/*0:0*/")
    unlock_wid = sig("decode__DOT__decode_sched_wid_r", "/*2:0*/")
    fetch = "device_->rootp->vlSymsp->TOP__" + base + "fetch_if"
    bus = "device_->rootp->vlSymsp->TOP__" + base + "fetch_icache_if__BRA__0__KET__"
    code = f"""
    {{
        const auto tick = (unsigned long long)(timestamp / 2);
        static uint32_t last_decode_pc[8] = {{}};
        auto log_front = [&](const char* point, uint32_t wid, uint32_t pc) {{
            if (!((pc >= 0x800006e0u && pc <= 0x80000704u) ||
                  (pc >= 0x80000e08u && pc <= 0x80000e1cu))) return;
            bool control = pc == 0x800006fcu || pc == 0x80000704u ||
                           pc == 0x80000e14u || pc == 0x80000e1cu;
            if (control)
                fprintf(stderr, "FMA stage=front_control point=%s cycle=%llu core=1 wid=%u slot=%u pc=%08x\\n",
                        point, tick, wid, wid%4, pc);
            else
                fprintf(stderr, "FMA stage=%s cycle=%llu core=1 wid=%u slot=%u pc=%08x\\n",
                        point, tick, wid, wid%4, pc);
        }};
        // schedule out_buf input packs mask, PC, wid, cta_id, uuid (LSB last).
        if ({schedule}) {{
            uint64_t packed = ((uint64_t){packet}[1] << 32) | {packet}[0];
            log_front("schedule", (packed >> 4) & 7, uint32_t((packed >> 7) << 2));
        }}
        // Fetch request buffer packs word address above its four-bit tag.
        if ({enqueue}) {{
            uint64_t v = {enq_packet};
            log_front("fetchq", v & 7, uint32_t((v >> 4) << 2));
        }}
        // For VX_stream_buffer, valid_out && flow_out equals valid_out && ready_out.
        if ({valid} && {flow}) {{
            uint64_t v = {ic_packet};
            log_front("ic_req", v & 7, uint32_t((v >> 4) << 2));
        }}
        // Registered feedback refers to the preceding decode, including on edges
        // when the next warp's response is accepted.
        if ({feedback} && {unlock}) {{
            unsigned w = {unlock_wid};
            log_front("unlock", w, last_decode_pc[w]);
        }}
        if ({bus}.rsp_valid && {bus}.rsp_ready) {{
            const auto& v = {fetch}.data;  // instr[31:0], PC[61:32], wid[99:97]
            unsigned w = (v[3] >> 1) & 7;
            uint32_t pc = v[1] << 2;
            last_decode_pc[w] = pc;
            log_front("decode", w, pc);
        }}
    }}
"""
    marker = "    device_->clk = 1;\n    this->eval();"
    assert processor.count(marker) == 1
    return processor.replace(marker, code + "\n" + marker)
