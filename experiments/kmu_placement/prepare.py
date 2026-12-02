"""Prepare an isolated v3.0 SimX source tree for the placement experiment."""
import os
from pathlib import Path
import shutil
import subprocess

HERE = Path(__file__).resolve().parent
WORK = Path(os.environ.get("PROJECT20_WORK_ROOT", Path.home() / "cs254a/project20"))
BASE = WORK / "vortex"
SRC = WORK / "kmu-placement-v3" / "vortex"
PIN = "7fe19369587c087f902c3e2bc2add612aa910a95"


def run(*args, cwd):
    subprocess.run(args, cwd=cwd, check=True)


def main():
    if subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=BASE, text=True).strip() != PIN:
        raise ValueError("Expected the original pinned Vortex v3.0 source")
    if not SRC.exists():
        SRC.parent.mkdir(parents=True, exist_ok=True)
        run("git", "clone", "--local", "--no-checkout", str(BASE), str(SRC), cwd=WORK)
        run("git", "checkout", "--detach", PIN, cwd=SRC)
    if subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=SRC, text=True).strip() != PIN:
        raise ValueError("Unexpected revision in the isolated tree")
    if not (SRC / ".placement-deps-ready").exists():
        shutil.copytree(BASE / "third_party", SRC / "third_party", dirs_exist_ok=True,
                        ignore=shutil.ignore_patterns(".git"))
        (SRC / ".placement-deps-ready").touch()
    patch = str(HERE / "kmu.patch")
    applied = subprocess.run(["git", "apply", "--reverse", "--check", patch],
                             cwd=SRC, capture_output=True).returncode == 0
    if not applied:
        run("git", "apply", "--check", patch, cwd=SRC)
        run("git", "apply", patch, cwd=SRC)
    source_app = HERE.parent / "spatial_gemm" / "spatial_gemm"
    dest = SRC / "tests/regression/spatial_gemm"
    dest.mkdir(exist_ok=True)
    for name in ("main.cpp", "kernel.cpp", "common.h", "Makefile"):
        shutil.copyfile(source_app / name, dest / name)
    run("git", "apply", str(HERE / "spatial_host.patch"), cwd=SRC)


if __name__ == "__main__":
    main()
