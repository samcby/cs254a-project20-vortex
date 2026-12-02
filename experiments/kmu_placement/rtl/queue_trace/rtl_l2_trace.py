"""Passively log accepted L2 AMO hits in the existing two-core Verilated DUT.

At the rising edge the cache captures old value, operand, operation, source port
and address into cmp_* only when do_store_st1 && !pipe_stall. The settled
cmp_valid just after that edge therefore marks the RMW serialization point for
the SWAP and ADD probe uses. wb_data_w is the arithmetic result for the lane.
An eventual data-array writeback can occur later. Cycle n labels both the
low-phase request handshake and the corresponding rising-edge capture.
"""

import re
import shlex
import shutil
import subprocess
import sys
from pathlib import Path


def instrument(processor, header):
    """Add a post-rising-edge sampler. The caller includes the generated root header."""
    stem = (r"(rtlsim_shim__DOT__vortex__DOT__g_clusters__BRA__0__KET____DOT__cluster__DOT__"
            r"l2cache__DOT__g_cache__DOT__cache__DOT__g_banks__BRA__(\d+)__KET____DOT__bank__DOT__"
            r"g_amo__DOT__amo__DOT__g_commit__DOT__)")
    banks = sorted((int(bank), prefix) for prefix, bank in re.findall(r"\s" + stem + r"cmp_valid;", header))
    # WGMMA+DPI build: interleaved 128-byte lines; L2 requests are 64-byte words.
    # Check the actual elaboration (four banks), not the offline default bank count.
    assert [bank for bank, _ in banks] == [0, 1, 2, 3]
    sampler = []
    for bank, prefix in banks:
        def sig(name):
            assert re.search(r"\s" + re.escape(prefix + name) + ";", header), name
            return "device_->rootp->" + prefix + name

        s = {name: sig(name) for name in ("cmp_valid", "cmp_addr", "cmp_wsel", "cmp_lane", "cmp_bit_off",
                                           "cmp_idx", "cmp_tag", "cmp_op", "cmp_old", "cmp_rhs", "wb_data_w")}
        sampler += [
            f"if ({s['cmp_valid']}) {{",
            f"  unsigned addr = (unsigned({s['cmp_addr']}) * 4 + {bank}) * 128"
            f" + unsigned({s['cmp_wsel']}) * 64 + unsigned({s['cmp_lane']}) * 8 + ({s['cmp_bit_off']} >> 3);",
            '  fprintf(stderr, "L2_AMO cycle=%llu bank=%u addr=0x%08x port=%u tag=%u op=%u old=%u rhs=%u new=%u\\n",',
            f"      static_cast<unsigned long long>(timestamp / 2 - 1), {bank}u, addr,"
            f" unsigned({s['cmp_idx']}), unsigned({s['cmp_tag']}), unsigned({s['cmp_op']}),",
            f"      unsigned({s['cmp_old']}), unsigned({s['cmp_rhs']}),"
            f" unsigned({s['wb_data_w']} >> {s['cmp_bit_off']}));",
            "}",
        ]
    marker = "    this->mem_bus_eval(1);"
    assert processor.count(marker) == 1
    return processor.replace(marker, "\n".join(sampler) + "\n" + marker)


def build(src, transform=instrument, name="queue-l2-observer"):
    runtime = src / "build32-rtl-placement-dpi/sw/runtime"
    objects = runtime / "librtlsim.so.obj_dir"
    out = src / "build32-rtl-placement-dpi" / name
    out.mkdir(exist_ok=True)
    original = src / "sim/rtlsim/processor.cpp"
    proc = original.read_text()
    include = '#include "Vrtlsim_shim.h"'
    assert proc.count(include) == 1
    proc = proc.replace(include, include + '\n#include "Vrtlsim_shim___024root.h"')
    wrapper = out / "processor.cpp"
    wrapper.write_text(transform(proc, (objects / "Vrtlsim_shim___024root.h").read_text()))

    def recipe(prereq, target, token):
        output = subprocess.check_output(["make", "-n", "-f", "Vrtlsim_shim.mk", "-W", str(prereq), target],
                                         cwd=objects, text=True)
        cmds = [shlex.split(line) for line in output.splitlines() if token in line and re.search(r"\+\+\s", line)]
        assert len(cmds) == 1, output
        return cmds[0]

    compile_cmd = recipe(original, "processor.o", " -c ")
    compile_cmd[compile_cmd.index(str(original))] = str(wrapper)
    compile_cmd[compile_cmd.index("processor.o")] = str(out / "processor.o")
    subprocess.run(compile_cmd + ["-I" + str(original.parent)], cwd=objects, check=True)
    target = str(runtime) + "/rtlsim/../librtlsim.so"
    link = recipe("processor.o", target, " -shared ")
    link[link.index("processor.o")] = str(out / "processor.o")
    link[link.index(target)] = str(out / "librtlsim.so")
    subprocess.run(link, cwd=objects, check=True)
    for lib in ("libvortex.so", "libvortex-rtlsim.so"):
        shutil.copy2(runtime / lib, out / lib)
    return out


if __name__ == "__main__":
    print(build(Path(sys.argv[1]).resolve()))
