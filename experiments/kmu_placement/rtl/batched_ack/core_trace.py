"""Replay the selected four-tile device image with the passive RTL LSU/commit probes."""
import argparse
import csv
import hashlib
import os
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "batched_publish"))
from check_runs import run

APP = {"single_ack": "spatial_gemm_publish_pair", "pair_ack": "spatial_gemm_ack_pair"}


def write_instructions(dump, destination):
    with destination.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["pc", "mnemonic", "operands"])
        for line in dump.read_text().splitlines():
            match = re.match(r"^\s*([0-9a-f]+):\s+[0-9a-f]+\s+(\S+)\s+(.+)$", line)
            if not match:
                continue
            pc, ins, operands = match.groups()
            if ins in ("flw", "fsw", "amoadd.w.aqrl") or (ins == "csrr" and operands.endswith(", mcycle")):
                writer.writerow([pc, ins, operands])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("policy", choices=APP)
    parser.add_argument("out", type=Path, nargs="?", default=HERE / "results")
    parser.add_argument("--instructions-only", action="store_true")
    parser.add_argument("--matched-layout", action="store_true", help="use the one-byte policy selector images")
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(exist_ok=True, parents=True)
    src = Path(os.environ.get("PROJECT20_WORK_ROOT", Path.home() / "cs254a/project20")) / "kmu-placement-rtl/vortex"
    name = "spatial_gemm_ack_layout_" + args.policy.removesuffix("_ack") if args.matched_layout else APP[args.policy]
    app = src / "build32-rtl-placement-system/tests/regression" / name
    # Store only instructions used to distinguish data accesses, flag polls and
    # the two low-word MCYCLE reads around wait_seq in the generated code.
    write_instructions(app / "kernel.dump", out / f"ops_{args.policy}.csv")
    if not args.instructions_only:
        print("LSU replay kernel SHA-256", hashlib.sha256((app / "kernel.vxbin").read_bytes()).hexdigest(), flush=True)
        run(app, src / "build32-rtl-placement-dpi/queue-core-observer", "rtlsim", out / f"core_{args.policy}.log.gz")


if __name__ == "__main__":
    main()
