"""Run the four-tile split application with the established dual-core RTL observer."""
import argparse
import hashlib
import os
from pathlib import Path
import subprocess
import sys


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "gemm_trace"))
from rtl_fence_trace import instrument, rtl_l2_trace


def digest(path):
    with path.open("rb") as stream:
        sha = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            sha.update(block)
    return sha.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["prepare", "single", "pair"])
    parser.add_argument("--kernel", type=Path, help="Pair kernel image named kernel.vxbin")
    parser.add_argument("--out", type=Path, default=HERE / "results")
    args = parser.parse_args()
    root = Path(os.environ.get("PROJECT20_WORK_ROOT", Path.home() / "cs254a/project20"))
    src = root / "kmu-placement-rtl/vortex"
    app = src / "build32-rtl-placement-system/tests/regression/spatial_gemm"
    if args.mode == "prepare":
        print(rtl_l2_trace.build(src, instrument, "gemm-fence-observer"))
        return
    if (args.mode == "pair") != (args.kernel is not None):
        parser.error("supply --kernel exactly for the pair case")
    overlay = src / "build32-rtl-placement-dpi/gemm-fence-observer"
    host = app / "spatial_gemm"
    image = args.kernel.resolve() if args.kernel else app / "kernel.vxbin"
    if image.name != "kernel.vxbin":
        parser.error("the host loads kernel.vxbin from the image directory")
    baseline_digest = (HERE.parent / "system-results/kernel.sha256").read_text().split()[0]
    image_digest = digest(image)
    if (image_digest == baseline_digest) != (args.mode == "single"):
        raise RuntimeError("kernel hash does not match selected scheduling policy")
    env = dict(os.environ, VORTEX_DRIVER="rtlsim", LD_LIBRARY_PATH=str(overlay))
    for name in ("SIMX_FUNCTIONAL", "VORTEX_PROFILING", "KMU_TWO_TILES"):
        env.pop(name, None)
    args.out.mkdir(exist_ok=True, parents=True)
    log = args.out / f"rtl_{args.mode}.log"
    with log.open("w") as stream:
        for label, value in (("kernel", image_digest), ("host", digest(host)),
                             ("observer", digest(overlay / "librtlsim.so"))):
            print(f"INPUT {label}_sha256={value}", file=stream)
        stream.flush()
        subprocess.run(["timeout", "1500", "stdbuf", "-oL", "-eL", host, "split", "16", "1", "0,1"],
                       cwd=image.parent, env=env, stdout=stream, stderr=subprocess.STDOUT, check=True)
    lines = log.read_text().splitlines()
    if lines[-1] != "PASSED!" or sum(s.startswith("RUN_BEGIN ") for s in lines) != 1:
        raise RuntimeError(f"incomplete RTL launch; inspect {log}")
    print("\n".join(s for s in lines if s.startswith(("RUN_", "INPUT ", "RESULT ", "STAGES ", "PASSED!"))))


if __name__ == "__main__":
    main()
