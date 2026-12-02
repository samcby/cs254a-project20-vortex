"""Replay the fused entry point in the eight-tile PP host/image on timing SimX and RTL."""
import argparse
from contextlib import ExitStack
import gzip
import os
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from batched_publish.run_rtl import digest
from factorial_eight_fused.analyze import check_fused, unique
from factorial_queue_eight.run_rtl import hashes_from


def replay(out, backend, runtime, image, host, hashes):
    label = "rtl" if backend == "rtlsim" else "simx"
    log = out / f"{label}_fused.log"
    pending = log.with_suffix(".log.part")
    core = out / "core_fused.log.gz"
    core_pending = core.with_suffix(".gz.part")
    env = dict(os.environ, VORTEX_DRIVER=backend, LD_LIBRARY_PATH=str(runtime))
    for key in ("KMU_TWO_TILES", "SIMX_FUNCTIONAL", "VORTEX_PROFILING"):
        env.pop(key, None)
    with tempfile.TemporaryDirectory(prefix=f"p20-fused-eight-{label}-") as scratch, ExitStack() as stack:
        (Path(scratch) / "kernel.vxbin").symlink_to(image)
        compact = stack.enter_context(pending.open("wb"))
        full = stack.enter_context(gzip.open(core_pending, "wb")) if label == "rtl" else None
        prefix = "".join(f"INPUT {k}_sha256={v}\n" for k, v in hashes.items()).encode()
        compact.write(prefix)
        if full:
            full.write(prefix)
        command = ["timeout", "1500", "stdbuf", "-oL", "-eL", host, "fused", "16", "1", "default"]
        core_lines = 0
        with subprocess.Popen(command, cwd=scratch, env=env, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT) as proc:
            for line in proc.stdout:
                if full:
                    full.write(line)
                if full and line.startswith(b"CORE "):
                    core_lines += 1
                else:
                    compact.write(line)
                    compact.flush()
            if proc.wait():
                raise RuntimeError(f"{label} simulation failed; see {pending}")
    lines = pending.read_text().splitlines()
    check_fused(lines)
    if label == "rtl":
        assert core_lines and sum(s.startswith("RUN_BEGIN ") for s in lines) == 1
        assert sum(s.startswith("RUN_END ") and s.endswith("busy=0") for s in lines) == 1
        core_pending.replace(core)
    pending.replace(log)
    print(label, unique(lines, "RESULT "), flush=True)


def main(out):
    out.mkdir(parents=True, exist_ok=True)
    reference = HERE.parent / "factorial_queue_eight/results"
    manifest = hashes_from(reference / "images.sha256")
    pp_inputs = dict(s.split()[1].split("=") for s in (reference / "rtl_pp.log").read_text().splitlines()
                     if s.startswith("INPUT "))
    root = Path(os.environ.get("PROJECT20_WORK_ROOT", Path.home() / "cs254a/project20"))
    src = root / "kmu-placement-rtl/vortex"
    build = src / "build32-rtl-placement-system"
    apps = build / "tests/regression"
    rtl = src / "build32-rtl-placement-dpi"
    observer = rtl / "factorial-observer"
    runtime = build / "sw/runtime"
    image = apps / "spatial_gemm_factor_pp/kernel.vxbin"
    host = apps / "spatial_gemm_factor_eight/spatial_gemm"
    common = dict(kernel=digest(image), host=digest(host))
    for key, path in (("kernel", image), ("host", host)):
        assert common[key] == manifest[path.relative_to(apps).as_posix()]
    hardware = dict(**common, observer=digest(observer / "librtlsim.so"),
                    config=digest(rtl / "sw/runtime/rtlsim_config.stamp"))
    assert {k+"_sha256": v for k,v in hardware.items()} == pp_inputs
    software = dict(**common, simx=digest(runtime / "libsimx.so"),
                    simx_config=digest(runtime / "simx_config.stamp"))
    replay(out, "simx", runtime, image, host, software)
    replay(out, "rtlsim", observer, image, host, hardware)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path, nargs="?", default=HERE / "results")
    main(p.parse_args().out.resolve())
