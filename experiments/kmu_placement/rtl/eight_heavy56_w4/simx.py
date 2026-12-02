"""Run both consumer widths independently on the matched host and device images."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from batched_publish.run_rtl import digest
from factorial_queue_eight.run_rtl import hashes_from
from eight_heavy56.reference import main as write_reference


def check_simx(text, workers, rows):
    prefix, full = rows
    lines = text.splitlines()
    assert lines[-1] == "PASSED!"
    assert f"HEAVY fmas_per_element=56 post_warps={workers}" in lines
    assert "LAUNCH block_threads=256" in lines
    assert f"PREFIX elements={prefix[0]} output_hash={prefix[1]}" in lines
    assert "FLAGS ready=7,8 ack=7,8" in lines
    stages, = (line for line in lines if line.startswith("STAGES "))
    result, = (line for line in lines if line.startswith("RESULT "))
    assert "core0=0 core1=1 tiles0=8 tiles1=8" in stages
    assert stages.endswith("tcu0=16384 tcu1=0")
    assert f"output_hash={full[1]} errors=0 slot_errors=0 flag_errors=0" in result
    assert f"positive={full[2]} negative={full[3]} zero={full[4]}" in result


def main(out, *, app_name="spatial_gemm_eight_heavy56_w4", widths=(4, 8), cases=None):
    work = Path(os.environ.get("PROJECT20_WORK_ROOT", Path.home()/"cs254a/project20"))
    build = work/"kmu-placement-rtl/vortex/build32-rtl-placement-system"
    apps = build/"tests/regression"
    app = apps/app_name
    runtime = build/"sw/runtime"
    host, image = app/"spatial_gemm", app/"kernel.vxbin"
    manifest = hashes_from(out/"images.sha256")
    inputs = dict(kernel=digest(image), host=digest(host), simx=digest(runtime/"libsimx.so"),
                  simx_config=digest(runtime/"simx_config.stamp"))
    for key, file in (("kernel",image), ("host",host)):
        assert inputs[key] == manifest[file.relative_to(apps).as_posix()]
    env = dict(os.environ, VORTEX_DRIVER="simx", LD_LIBRARY_PATH=str(runtime))
    for key in ("SIMX_FUNCTIONAL","VORTEX_PROFILING","KMU_TWO_TILES"):
        env.pop(key, None)
    write_reference(out/"gold.txt", None)
    rows = [line.split() for line in (out/"gold.txt").read_text().splitlines()[1:]]
    prefix = "".join(f"INPUT {key}_sha256={value}\n" for key,value in inputs.items())
    if cases is None:
        cases = [(width, None) for width in widths]
    for workers, elements in cases:
        label = f"w{workers}" if elements is None else f"w{workers}e{elements}"
        batch_arg = [] if elements is None else [str(elements)]
        with tempfile.TemporaryDirectory(prefix="cs254a-width-simx-") as scratch:
            (Path(scratch)/"kernel.vxbin").symlink_to(image)
            result = subprocess.run([host,"split","256","1",str(workers),*batch_arg,"0,1"], cwd=scratch, env=env,
                                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=300)
        dest = out/f"simx_{label}.log"
        pending = dest.with_suffix(".log.part")
        pending.write_bytes(prefix.encode()+result.stdout)
        print(result.stdout.decode().strip(), flush=True)
        result.check_returncode()
        check_simx(result.stdout.decode(), workers, rows)
        if elements is not None:
            assert result.stdout.decode().splitlines().count(f"BATCH elements_per_lane={elements}") == 1
        pending.replace(dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", nargs="?", type=Path, default=HERE/"results")
    main(parser.parse_args().out.resolve())
