"""Add read-only event counters to an isolated SimX model."""
import shutil
import sys
from pathlib import Path

src, dest, build = map(Path, sys.argv[1:])
shutil.copytree(src / "sim/simx", dest, dirs_exist_ok=True)


def change(path, before, after):
    text = path.read_text()
    if text.count(before) != 1:
        raise ValueError(f"Unexpected source pattern in {path}: {before}")
    path.write_text(text.replace(before, after))


change(dest / "tcu/tcu_unit.h", "uint64_t latency = 0;",
       "uint64_t latency = 0;\n        uint64_t compute_slots = 0;")
change(dest / "tcu/tcu_unit.cpp", "          if (tpuArgs.is_setup_uop) {\n            setup_fired",
       "          if (!tpuArgs.is_setup_uop) ++perf_stats_.compute_slots;\n"
       "          if (tpuArgs.is_setup_uop) {\n            setup_fired")
change(dest / "processor_impl.h", "uint64_t perf_mem_writes_;",
       "uint64_t perf_mem_writes_;\n  uint64_t enabled_writes_ = 0;")
change(dest / "processor_impl.h", "uint64_t mem_writes = 0;",
       "uint64_t mem_writes = 0;\n    uint64_t enabled_write_bytes = 0;")
change(dest / "processor.cpp", "perf_mem_writes_ += req.is_write();",
       "perf_mem_writes_ += req.is_write();\n"
       "      if (req.is_write() && req.data) enabled_writes_ += __builtin_popcountll(req.byteen);")
change(dest / "processor.cpp", "perf_mem_writes_ = 0;", "perf_mem_writes_ = 0;\n  enabled_writes_ = 0;")
change(dest / "processor.cpp", "perf.mem_writes  = perf_mem_writes_;",
       "perf.mem_writes  = perf_mem_writes_;\n  perf.enabled_write_bytes = enabled_writes_;")
change(dest / "csr_unit.cpp", "CSR_READ_64(VX_CSR_MPM_TCU_LMEM_READS,",
       "CSR_READ_64(0xB06, tcu_perf.compute_slots);\n        CSR_READ_64(VX_CSR_MPM_TCU_LMEM_READS,")
change(dest / "csr_unit.cpp", "CSR_READ_64(VX_CSR_MPM_MEM_READS,",
       "CSR_READ_64(0xB1E, proc_perf.enabled_write_bytes);\n        CSR_READ_64(VX_CSR_MPM_MEM_READS,")
mf = build / "sim/simx/Makefile"
if f"SRC_DIR = {dest}" not in mf.read_text():
    change(mf, "SRC_DIR = $(VORTEX_HOME)/sim/simx", f"SRC_DIR = {dest}")
