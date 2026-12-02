"""Check all executable bytes, verify the only changed instruction and run both SimX controls."""
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "batched_publish"))
from check_runs import run


def text_words(app):
    asm = (app / "kernel.dump").read_text().split("Disassembly of section .text:", 1)[1]
    asm = asm.split("Disassembly of section ", 1)[0]
    matches = re.finditer(r"^\s*([0-9a-f]+):\s+([0-9a-f]{8})\s+(.+)$", asm, re.MULTILINE)
    return {int(m[1], 16): (int(m[2], 16), m[3].strip()) for m in matches}


def main(apps, out):
    caches = [apps / ("spatial_gemm_ack_layout_" + p) for p in ("single", "pair")]
    a, b = [(p / "kernel.vxbin").read_bytes() for p in caches]
    assert len(a) == len(b)
    offset, = [i for i in range(len(a)) if a[i] != b[i]]
    assert b[offset] == a[offset] + 0x10
    first, second = map(text_words, caches)
    assert len(first) > 500 and first.keys() == second.keys()
    pc, = [p for p in first if first[p][0] != second[p][0]]
    w0, asm0 = first[pc]
    w1, asm1 = second[pc]
    # RISC-V ADDI rd, x0, imm; every bit but rd is known in this pair.
    assert w0 & ~0xf80 == 0x13 and w1 == w0 | (1 << 20)
    note = (f"Device image: {len(a)} bytes, one byte differs at file offset {offset:#x}\n"
            f".text: {len(first)} 32-bit instructions, one word differs at {pc:#x}\n"
            f"Single: {w0:08x} {asm0}\nPair:   {w1:08x} {asm1}\n")
    (out / "layout.txt").write_text(note)
    print(note)
    for name, app in zip(("single", "pair"), caches):
        run(app, apps.parents[1] / "sw/runtime", "simx", out / f"simx_{name}.log")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
