"""Change the static handoff boundary in a private copy of the R64 benchmark."""
from pathlib import Path
import sys

root = Path(sys.argv[1])
prefix = int(sys.argv[2])
assert prefix in (0, 4, 8, 16)

def replace(name, old, new):
    path = root / name
    text = path.read_text()
    if text.count(old) != 1:
        raise ValueError(f"{name}: expected one occurrence of {old!r}")
    path.write_text(text.replace(old, new))

replace("post.h", "template<unsigned Count, typename Values>",
        "template<unsigned Count, unsigned Rounds = POST_ROUNDS, bool Relu = true, typename Values>")
replace("post.h", "    values[j] = __builtin_fmaxf(values[j], 0.0f);",
        "    if constexpr (Relu) values[j] = __builtin_fmaxf(values[j], 0.0f);")
replace("post.h", "r < POST_ROUNDS", "r < Rounds")
# The prefix only touches the local accumulator; it can run before acquiring the output slot.
replace("kernel.cpp", "    if constexpr (Split) {", f"""    if constexpr (Split) {{
      postprocess<ctx::fragment_acc::NR, {prefix}>(frag.data);""")
replace("kernel.cpp", "postprocess<4>(values);", f"postprocess<4, POST_ROUNDS - {prefix}, false>(values);")
replace("main.cpp", "      slot_errors += split ? channel.data[s][i] != raw[r * arg.N + c]",
        f"""      float intermediate = std::fmax(raw[r * arg.N + c], 0.0f);
      for (int j = 0; j < {prefix}; ++j)
        intermediate = std::fma(intermediate, 0.984375f, 0.03125f);
      slot_errors += split ? channel.data[s][i] != intermediate""")

