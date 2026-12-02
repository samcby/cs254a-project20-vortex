"""Launch one consumer ACK policy on the shared two-core fence/L2 RTL observer."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "batched_publish"))
from run_rtl import digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("policy", choices=("single_ack", "pair_ack"))
    parser.add_argument("out", type=Path, nargs="?", help="Directory containing the build's images.sha256")
    parser.add_argument("--layout-control", action="store_true",
                        help="Use the layout-matched consumer binaries and their separate results directory")
    args = parser.parse_args()
    root = Path(os.environ.get("PROJECT20_WORK_ROOT", Path.home() / "cs254a/project20"))
    src = root / "kmu-placement-rtl/vortex"
    apps = src / "build32-rtl-placement-system/tests/regression"
    rtl = src / "build32-rtl-placement-dpi"
    observer = rtl / "gemm-fence-observer"
    host = apps / "spatial_gemm/spatial_gemm"
    if args.layout_control:
        app = "spatial_gemm_ack_layout_" + args.policy.split("_")[0]
    else:
        app = "spatial_gemm_publish_pair" if args.policy == "single_ack" else "spatial_gemm_ack_pair"
    image = apps / app / "kernel.vxbin"
    out = args.out or ((HERE / "layout_control" if args.layout_control else HERE) / "results")
    out.mkdir(parents=True, exist_ok=True)
    source = out / "images.sha256"
    hashes = {p: h for h, p in (line.split() for line in source.read_text().splitlines())}
    image_hash = digest(image)
    host_hash = digest(host)
    assert image_hash == hashes[app + "/kernel.vxbin"]
    assert host_hash == digest(apps / app / "spatial_gemm") == hashes[app + "/spatial_gemm"]
    log = out / f"rtl_{args.policy}.log"
    env = dict(os.environ, VORTEX_DRIVER="rtlsim", LD_LIBRARY_PATH=str(observer))
    for name in ("SIMX_FUNCTIONAL", "VORTEX_PROFILING", "KMU_TWO_TILES"):
        env.pop(name, None)
    with tempfile.TemporaryDirectory(prefix="vortex-ack-") as scratch, log.open("w") as stream:
        (Path(scratch) / "kernel.vxbin").symlink_to(image)
        for label, value in (("kernel", image_hash), ("host", host_hash),
                             ("observer", digest(observer / "librtlsim.so")),
                             ("config", digest(rtl / "sw/runtime/rtlsim_config.stamp"))):
            print(f"INPUT {label}_sha256={value}", file=stream)
        stream.flush()
        subprocess.run(["timeout", "1500", "stdbuf", "-oL", "-eL", host, "split", "16", "1", "0,1"],
                       cwd=scratch, env=env, stdout=stream, stderr=subprocess.STDOUT, check=True)
    lines = log.read_text().splitlines()
    assert lines[-1] == "PASSED!" and sum(s.startswith("RUN_BEGIN ") for s in lines) == 1
    print("\n".join(s for s in lines if s.startswith(("RUN_", "INPUT ", "RESULT ", "STAGES ", "PASSED!"))))


if __name__ == "__main__":
    main()
