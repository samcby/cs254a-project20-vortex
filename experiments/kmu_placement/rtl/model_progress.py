"""Relink a copy of an existing DPI model with a read-only scheduler sampler."""
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys

src = Path(sys.argv[1])
runtime = src / "build32-rtl-placement-dpi/sw/runtime"
objects = runtime / "librtlsim.so.obj_dir"
out = src / "build32-rtl-placement-dpi/progress-runtime"
out.mkdir(exist_ok=True)
original = src / "sim/rtlsim/processor.cpp"
processor = original.read_text()
processor = processor.replace('#include "Vrtlsim_shim.h"', '#include "Vrtlsim_shim.h"\n#include "Vrtlsim_shim___024root.h"')
header = (objects / "Vrtlsim_shim___024root.h").read_text()
snippet = ["if (timestamp && (timestamp % 20000 == 0)) {"]
for core in range(2):
    prefix = (f"rtlsim_shim__DOT__vortex__DOT__g_clusters__BRA__0__KET____DOT__cluster__DOT__"
              f"g_sockets__BRA__{core}__KET____DOT__socket__DOT__g_cores__BRA__0__KET____DOT__core__DOT__scheduler__DOT__")
    signals = {}
    for name in ("active_warps", "stalled_warps", "warp_pcs"):
        assert prefix + name + ";" in header
        signals[name] = "device_->rootp->" + prefix + name
    snippet += ["{", f"const unsigned active = {signals['active_warps']};",
                f"const auto& pcs = {signals['warp_pcs']};",
                f'fprintf(stderr, "SCHED cycle=%llu core={core} active=%02x stalled=%02x", '
                f'(unsigned long long)(timestamp / 2), active, unsigned({signals["stalled_warps"]}));',
                "for (unsigned w = 0; w < 8; ++w) {",
                "if (!(active & (1u << w))) continue;",
                "unsigned bit = w * 30, idx = bit / 32;",
                "uint64_t pair = pcs[idx]; if (idx + 1 < 8) pair |= uint64_t(pcs[idx+1]) << 32;",
                'fprintf(stderr, " w%u=%08x", w, unsigned(pair >> (bit % 32)) << 2);',
                '}', 'fputc(\'\\n\', stderr);', "}"]
snippet.append("}")
marker = "  void tick() {\n"
assert processor.count(marker) == 1
processor = processor.replace(marker, marker + "\n".join(snippet) + "\n")
wrapper = out / "processor.cpp"
wrapper.write_text(processor)

def recipe(prereq, target, token):
    output = subprocess.check_output(["make", "-n", "-f", "Vrtlsim_shim.mk", "-W", str(prereq), str(target)],
                                     cwd=objects, text=True)
    commands = [shlex.split(line) for line in output.splitlines() if token in line and re.search(r"\+\+\s", line)]
    assert len(commands) == 1, output
    return commands[0]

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
