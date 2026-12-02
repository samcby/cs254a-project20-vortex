"""Recompile generated Verilator hot classes in a private directory, then link an existing observer."""
import argparse
import fcntl
import hashlib
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess


def generated_archive(objects, work, jobs):
    stamp = work / "model.sha256"
    signature = hashlib.sha256()
    for path in sorted(objects.iterdir()):
        if path.suffix in {".a", ".h", ".cpp", ".mk"}:
            signature.update(path.name.encode())
            signature.update(hashlib.sha256(path.read_bytes()).digest())
    identity = signature.hexdigest()
    if stamp.exists():
        if stamp.read_text().strip() != identity:
            raise ValueError(f"Model sources changed; use a fresh build directory: {work}")
        return work / "Vrtlsim_shim__ALL.a"
    for path in objects.iterdir():
        if path.is_file():
            shutil.copy2(path, work / path.name)
    classes = (work / "Vrtlsim_shim_classes.mk").read_text().replace("\\\n", " ")
    fast = []
    for tag in ("VM_CLASSES_FAST", "VM_SUPPORT_FAST"):
        match, = re.findall(rf"^{tag}\s*\+=\s*([^\n]+)$", classes, re.M)
        fast.extend(f"{name}.o" for name in match.split())
    make = ["make", "--no-print-directory", "-s", "-f", "Vrtlsim_shim.mk", "OPT_FAST=-O1"]
    subprocess.run(make + ["-W", "Vrtlsim_shim__pch.h", "Vrtlsim_shim__pch.h.fast.gch"], cwd=work, check=True)
    print(f"Compiling {len(fast)} generated hot objects at -O1 with {jobs} jobs.", flush=True)
    subprocess.run(make + ["-j", str(jobs), *fast], cwd=work, check=True)
    archive = work / "Vrtlsim_shim__ALL.a"
    existing = subprocess.check_output(["ar", "t", archive], text=True).splitlines()
    if not set(fast).issubset(existing):
        raise ValueError("Generated hot class is absent from the original archive")
    subprocess.run(["ar", "rs", archive, *fast], cwd=work, check=True)
    stamp.write_text(identity + "\n")
    return archive


def link_observer(build, objects, observer, archive, optimize_dpi):
    baseline = build / observer
    runtime = objects.parent
    dest = build / (f"{observer}-O1-dpiO3" if optimize_dpi else f"{observer}-O1")
    dest.mkdir(exist_ok=True)
    target = str(runtime) + "/rtlsim/../librtlsim.so"
    dry = subprocess.check_output(["make", "-n", "-f", "Vrtlsim_shim.mk", "-W", "processor.o", target],
                                  cwd=objects, text=True)
    cmd, = [shlex.split(line) for line in dry.splitlines() if " -shared " in line]
    cmd[cmd.index("processor.o")] = str(baseline / "processor.o")
    cmd[cmd.index("Vrtlsim_shim__ALL.a")] = str(archive)
    if optimize_dpi:
        # The software sample identifies these two original -O0 objects as hot.
        # Keep the linked SoftFloat implementation, rounding and RTL model intact.
        src = build.parent
        for obj, cpp in (("dpi_float.o", src / "hw/dpi/dpi_float.cpp"),
                         ("rvfloats.o", src / "sw/common/rvfloats.cpp")):
            dry = subprocess.check_output(["make", "-n", "-f", "Vrtlsim_shim.mk",
                                           "OPT_FAST=-O3", "-W", str(cpp), obj], cwd=objects, text=True)
            compile_cmd, = [shlex.split(line) for line in dry.splitlines() if " -c " in line]
            assert "-O3" in compile_cmd and "-ffast-math" not in compile_cmd
            compile_cmd[compile_cmd.index(obj)] = str(dest / obj)
            subprocess.run(compile_cmd, cwd=objects, check=True)
            cmd[cmd.index(obj)] = str(dest / obj)
    tmp = dest / "librtlsim.so.part"
    cmd[cmd.index(target)] = str(tmp)
    subprocess.run(cmd, cwd=objects, check=True)
    tmp.replace(dest / "librtlsim.so")
    for library in ("libvortex.so", "libvortex-rtlsim.so"):
        shutil.copy2(baseline / library, dest / library)
    print(dest, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--observer", default="long-observer", help="existing observer directory name")
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument("--optimize-dpi", action="store_true", help="also compile dpi_float and rvfloats with -O3")
    args = p.parse_args()
    if Path(args.observer).name != args.observer or args.jobs < 1:
        p.error("supply a single observer directory name and a positive job count")
    root = Path(os.environ.get("PROJECT20_WORK_ROOT", Path.home() / "cs254a/project20"))
    build = root / "kmu-placement-rtl/vortex/build32-rtl-placement-dpi"
    objects = build / "sw/runtime/librtlsim.so.obj_dir"
    work = build / "long-generated-O1"
    work.mkdir(exist_ok=True)
    with (work / "build.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        archive = generated_archive(objects, work, args.jobs)
        link_observer(build, objects, args.observer, archive, args.optimize_dpi)
