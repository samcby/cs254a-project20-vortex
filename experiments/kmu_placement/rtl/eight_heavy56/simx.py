"""Replay both heavy kernels in timing SimX with the archived device and host hashes."""
import argparse
import os
from pathlib import Path
import subprocess
import tempfile
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from batched_publish.run_rtl import digest
from factorial_queue_eight.run_rtl import hashes_from
from reference import main as check_reference


def main(out):
    work = Path(os.environ.get("PROJECT20_WORK_ROOT", Path.home()/"cs254a/project20"))
    build = work/"kmu-placement-rtl/vortex/build32-rtl-placement-system"
    apps = build/"tests/regression"
    app = apps/"spatial_gemm_eight_heavy56"
    runtime = build/"sw/runtime"
    host, image = app/"spatial_gemm", app/"kernel.vxbin"
    manifest = hashes_from(out/"images.sha256")
    inputs = dict(kernel=digest(image), host=digest(host), simx=digest(runtime/"libsimx.so"),
                  simx_config=digest(runtime/"simx_config.stamp"))
    for key, file in (("kernel",image), ("host",host)):
        assert inputs[key] == manifest[file.relative_to(apps).as_posix()]
    env = dict(os.environ, VORTEX_DRIVER="simx", LD_LIBRARY_PATH=str(runtime))
    for k in ("SIMX_FUNCTIONAL","VORTEX_PROFILING","KMU_TWO_TILES"):
        env.pop(k, None)
    for mode, entry, placement in (("fused","fused","default"), ("pp","split","0,1")):
        with tempfile.TemporaryDirectory(prefix="cs254a-heavy-simx-") as scratch:
            (Path(scratch)/"kernel.vxbin").symlink_to(image)
            result = subprocess.run([host,entry,"256","1",placement], cwd=scratch, env=env,
                                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=300)
        pending = out/f"simx_{mode}.log.part"
        prefix = "".join(f"INPUT {k}_sha256={v}\n" for k,v in inputs.items())
        pending.write_bytes(prefix.encode()+result.stdout)
        result.check_returncode()
        assert result.stdout.splitlines()[-1] == b"PASSED!"
        pending.replace(out/f"simx_{mode}.log")
        print(result.stdout.decode().strip(), flush=True)
    check_reference(out/"gold.txt",out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", nargs="?", type=Path, default=HERE/"results")
    main(p.parse_args().out.resolve())
