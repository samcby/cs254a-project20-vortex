"""Add matched one- and two-warp intra-core epilogues to the private 4+60 build."""
from pathlib import Path
import sys

directory = Path(sys.argv[1])
kernel = directory / "kernel.cpp"
host = directory / "main.cpp"


def replace_once(source, before, after):
    if source.count(before) != 1:
        raise ValueError(f"Expected one occurrence of {before!r}")
    return source.replace(before, after)


# Derive the heavy epilogue from the validated persistent GEMM–ReLU schedule.
# Leave the benchmark entry points of the original split4/split8 image intact.
source = kernel.read_text()
_, intra_mark, intra_tail = source.partition("__kernel void intra(")
intra, next_entry, _ = intra_tail.partition("__kernel void split4(")
if not (intra_mark and next_entry):
    raise ValueError("The expected intra and split4 entry points are missing")
intra = """template<unsigned PostWarps>
static inline __attribute__((always_inline)) void run_intra(""" + intra

for barrier, arrivals in ((4, 2), (6, 3)):
    before = f"(({barrier} << 8) | cta, kComputeWarps + 1)"
    if intra.count(before) != arrivals:
        raise ValueError(f"Unexpected number of output barrier {barrier} calls")
    intra = intra.replace(before, f"(({barrier} << 8) | cta, kComputeWarps + PostWarps)")

intra = replace_once(intra, """      constexpr uint32_t step = VX_CFG_NUM_THREADS;
      const uint32_t first_element = lane;""", """      constexpr uint32_t step = PostWarps * VX_CFG_NUM_THREADS;
      static_assert(kOutputElements % (4 * step) == 0);
      const uint32_t first_element = (rank - kComputeWarps - 1) * VX_CFG_NUM_THREADS + lane;""")
intra = replace_once(intra, """#pragma unroll
        for (uint32_t j = 0; j < 4; ++j) {
          const uint32_t i = base + j * step;
          float value = __builtin_fmaxf(tile[i], 0.0f);
          output[(row + i / kCols) * arg->N + col + i % kCols] = value;
        }""", """        float values[4];
#pragma unroll
        for (uint32_t j = 0; j < 4; ++j)
          values[j] = tile[base + j * step];
        postprocess<4>(values);
#pragma unroll
        for (uint32_t j = 0; j < 4; ++j) {
          const uint32_t i = base + j * step;
          output[(row + i / kCols) * arg->N + col + i % kCols] = values[j];
        }""")

kernel.write_text(source + "\n" + intra + """
__kernel void intra1(kernel_arg_t* __UNIFORM__ arg) { run_intra<1>(arg); }
__kernel void intra2(kernel_arg_t* __UNIFORM__ arg) { run_intra<2>(arg); }
""")

source = host.read_text()
source = replace_once(source, 'intra = mode == "intra";', 'intra = mode == "intra1" || mode == "intra2";')
source = replace_once(source, 'if (mode != "fused" && mode != "split8")',
                      'if (mode != "fused" && mode != "split8" && !intra)')
source = replace_once(source, 'width + (intra ? 2 : 0)',
                      'width + (intra ? 1 + (mode == "intra2" ? 2 : 1) : 0)')
host.write_text(source)

