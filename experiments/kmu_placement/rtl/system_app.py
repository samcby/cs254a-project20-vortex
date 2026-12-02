"""Prepare a small-size copy of the archived GEMM-ReLU placement harness."""
from pathlib import Path
import shutil
import subprocess
import sys

here = Path(__file__).resolve().parent
src = Path(sys.argv[1])
fenced = len(sys.argv) == 3 and sys.argv[2] == "fenced"
base = src / "tests/regression/spatial_gemm"
dst = base
if fenced:
    dst = src / "tests/regression/spatial_gemm_fenced"
    dst.mkdir(parents=True, exist_ok=True)
    for name in ("main.cpp", "probe.h", "kernel.cpp", "common.h", "Makefile"):
        shutil.copyfile(base / name, dst / name)
    makefile = (dst / "Makefile").read_text().replace("PROJECT := spatial_gemm", "PROJECT := spatial_gemm_fenced")
    (dst / "Makefile").write_text(makefile)
    body = (dst / "kernel.cpp").read_text()
    old_publish = "amoswap.w.aqrl zero, %1, (%0)"
    old_poll = "amoadd.w.aqrl %0, zero, (%1)"
    assert body.count(old_publish) == body.count(old_poll) == body.count("if (seen == target) break;") == 1
    body = body.replace(old_publish, r"fence rw, w\n\tsw %1, 0(%0)")
    body = body.replace(old_poll, "lw %0, 0(%1)")
    body = body.replace("if (seen == target) break;", 'if (seen == target) { asm volatile("fence r, rw" ::: "memory"); break; }')
    (dst / "kernel.cpp").write_text(body)
    sys.exit(0)
dst.mkdir(parents=True, exist_ok=True)
for name in ("main.cpp", "kernel.cpp", "common.h", "Makefile"):
    shutil.copyfile(here.parents[1] / "spatial_gemm/spatial_gemm" / name, dst / name)
with (here.parent / "spatial_host.patch").open() as changes:
    subprocess.run(["git", "apply", "-"], stdin=changes, cwd=src, check=True)
host = (dst / "main.cpp").read_text()
def edit(old, new):
    global host
    assert host.count(old) == 1, old
    host = host.replace(old, new)
edit("arg.M = 256; arg.N = 128;", 'arg.M = 64; arg.N = std::getenv("KMU_TWO_TILES") ? 64 : 128;')
edit("(arg.K != 64 && arg.K != 256)", "(arg.K != 16 && arg.K != 64 && arg.K != 256)")
# RTL increments each scheduler's MCYCLE only while that core is busy.
edit("cycles[0] == cycles[1] && cycles[0]", "cycles[0] > 0 && cycles[1] > 0")
edit("int main(int argc, char** argv) {", '#include "probe.h"\n\nint main(int argc, char** argv) {\n'
     '  if (argc == 2 && std::string(argv[1]) == "probe") return probe_ids();')
(dst / "main.cpp").write_text(host)
shutil.copyfile(here / "probe.h", dst / "probe.h")
with (dst / "kernel.cpp").open("a") as kernel:
    kernel.write("""
__kernel void placement_probe(uint64_t* __UNIFORM__ arg) {
  if (threadIdx.x == 0) {
    auto ids = reinterpret_cast<uint32_t*>(*arg);
    ids[blockIdx.x * 32] = vx_core_id();
  }
}
""")

