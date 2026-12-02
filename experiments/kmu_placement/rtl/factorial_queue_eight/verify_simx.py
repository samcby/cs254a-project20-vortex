"""Compute the matched four/eight-tile CPU fingerprints and test the original images in SimX."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import struct
import sys
import tempfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from batched_publish.check_runs import run
from factorial_queue_eight.run_rtl import CASES, check_eight


def reference_bits():
    """Raw 128 x 128 GEMM output as row-major FP32 bit patterns, with the original four-tile prefix."""
    state = 1

    def next_value():
        nonlocal state
        state = (1664525 * state + 1013904223) & 0xffffffff
        return state % 33 - 16

    k, n = 16, 128
    a = [next_value() for _ in range(64*k)]
    a[:k] = [0] * k
    b = [next_value() for _ in range(k*n)]
    b[::n] = [0] * k
    a.extend(next_value() for _ in range(64*k))
    assert a[:64*k] != a[64*k:]
    bits = []
    for row in range(128):
        for col in range(n):
            raw = sum(a[row*k+i] * b[i*n+col] for i in range(k))
            word, = struct.unpack("<I", struct.pack("<f", raw/256))
            bits.append(word)
    return bits


def reference():
    fingerprint = 14695981039346656037
    positive = negative = zero = 0
    rows = []
    for count, word in enumerate(reference_bits(), 1):
        sign = word >> 31
        negative += sign
        zero += word == 0
        positive += sign == 0 and word != 0
        relu = 0 if sign else word
        fingerprint = ((fingerprint ^ relu)*1099511628211) & 0xffffffffffffffff
        if count in (8192, 16384):
            rows.append((count//128, count, fingerprint, positive, negative, zero))
    return rows


def main(apps, out):
    rows = reference()
    assert rows[0][2] == 8943531074603557669 and rows[1][2] == 15631502380917375781
    (out / "cpu_reference.txt").write_text(
        "rows elements output_hash positive negative zero\n" +
        "".join(" ".join(map(str, row)) + "\n" for row in rows))
    runtime = apps.parents[1] / "sw/runtime"
    host = apps / "spatial_gemm_factor_eight/spatial_gemm"

    def replay(case):
        with tempfile.TemporaryDirectory(prefix=f"p20-eight-{case}-") as scratch:
            app = Path(scratch)
            (app / "spatial_gemm").symlink_to(host)
            (app / "kernel.vxbin").symlink_to(apps / f"spatial_gemm_factor_{case}/kernel.vxbin")
            log = out / f"simx_{case}.log"
            pending = log.with_suffix(".part")
            run(app, runtime, "simx", pending)
            lines = pending.read_text().splitlines()
            check_eight(lines)
            assert any("positive=7973 negative=8137 zero=274" in line for line in lines)
            pending.replace(log)

    with ThreadPoolExecutor(max_workers=len(CASES)) as pool:
        list(pool.map(replay, CASES))


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve())
