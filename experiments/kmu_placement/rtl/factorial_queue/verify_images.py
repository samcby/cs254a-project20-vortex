"""Check both policy immediates, then run the four four-tile functional controls."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from batched_ack.layout_control.verify_layout import run, text_words


def differences(a, b):
    assert len(a) == len(b)
    return {i for i in range(len(a)) if a[i] != b[i]}


def main(apps, out):
    policies = ("ss", "sp", "ps", "pp")
    images = {}
    words = {}
    for name in policies:
        app = apps / ("spatial_gemm_factor_" + name)
        images[name] = (app / "kernel.vxbin").read_bytes()
        words[name] = text_words(app)
        assert words[name].keys() == words["ss"].keys()
    offsets, pcs = {}, {}
    for role, case in (("publish", "ps"), ("ack", "sp")):
        offset, = differences(images["ss"], images[case])
        pc, = {pc for pc, (word, _) in words["ss"].items() if words[case][pc][0] != word}
        word0 = words["ss"][pc][0]
        assert word0 & ~0xf80 == 0x13  # ADDI rd, x0, 0
        assert words[case][pc][0] == word0 | (1 << 20)
        assert images[case][offset] == images["ss"][offset] + 0x10
        offsets[role], pcs[role] = offset, pc
    assert offsets["publish"] != offsets["ack"] and pcs["publish"] != pcs["ack"]
    for name in policies:
        expected = bytearray(images["ss"])
        for letter, role in zip(name, ("publish", "ack")):
            if letter == "p":
                expected[offsets[role]] += 0x10
        assert images[name] == expected
        for pc, (base, _) in words["ss"].items():
            expected_word = base
            if (pc == pcs["publish"] and name[0] == "p") or (pc == pcs["ack"] and name[1] == "p"):
                expected_word |= 1 << 20
            assert words[name][pc][0] == expected_word
    note = [f'Image bytes: {len(images["ss"])}. Instructions in .text: {len(words["ss"])}.']
    for role, case in (("publish", "ps"), ("ack", "sp")):
        pc = pcs[role]
        note.append(f'{role}: byte offset {offsets[role]:#x}, PC {pc:#x}, '
                    f'{words["ss"][pc][0]:08x} -> {words[case][pc][0]:08x}')
    note.append("All four complete device images match after accounting for these two independent immediates.")
    (out / "layout.txt").write_text("\n".join(note) + "\n")
    print("\n".join(note), flush=True)
    runtime = apps.parents[1] / "sw/runtime"
    for name in policies:
        log = out / f"simx_{name}.log"
        run(apps / ("spatial_gemm_factor_" + name), runtime, "simx", log)
        lines = log.read_text().splitlines()
        assert "PLACEMENT requested=0,1" in lines and lines[-1] == "PASSED!"
        result, = [s for s in lines if s.startswith("RESULT ")]
        stages, = [s for s in lines if s.startswith("STAGES ")]
        assert "output_hash=8943531074603557669 errors=0 slot_errors=0 flag_errors=0" in result
        assert "mode=split M=64 N=128 K=16 seed=1 " in result
        assert "core0=0 core1=1 tiles0=4 tiles1=4 " in stages and stages.endswith("tcu0=512 tcu1=0")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
