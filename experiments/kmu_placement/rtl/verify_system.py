"""Audit the dual-core RTL and SimX launches from their completed host logs."""
import csv
from pathlib import Path
import sys

out = Path(sys.argv[1])
rtl = sys.argv[2] if len(sys.argv) > 2 else "rtlsim"
if rtl not in ("rtlsim", "rtlsim_dpi"):
    raise SystemExit("expected rtlsim or rtlsim_dpi as the second argument")
order = ("default", "0,1", "1,0", "default")
def parse(line):
    return dict(col.split("=", 1) for col in line.split()[1:])

compact = out / "compact_rtlsim_probe.log"
if compact.exists():
    compact_lines = compact.read_text().splitlines()
    compact_ids = [parse(line) for line in compact_lines if line.startswith("PROBE ")]
    assert compact_lines[-1] == "PASSED!" and len(compact_ids) == len(order)
    for expect, ident in zip(order, compact_ids):
        probe_ids = int(ident["cta0"]), int(ident["cta1"])
        assert ident["requested"] == expect and ident["pass"] == "1"
        assert all(core in (0, 1) for core in probe_ids)
        if expect != "default":
            assert probe_ids == tuple(map(int, expect.split(",")))

rows = []
for driver in ("simx", rtl):
    probe = (out / f"{driver}_probe.log").read_text().splitlines()
    gemm = (out / f"{driver}_gemm.log").read_text().splitlines()
    assert probe[-1] == "PASSED!"
    launches = [(f"{driver}_gemm.log", i + 1) for i in range(4)]
    if driver == "rtlsim_dpi" and gemm[-1] != "PASSED!":
        # The initial aggregate wall-clock limit expired during launch 2.
        # Each selected RESULT is still checked from the CPU, queue and counters.
        first = [line for line in gemm if line.startswith(("PLACEMENT ", "STAGES ", "RESULT "))]
        assert len(first) == 3 and first[0] == "PLACEMENT requested=default"
        gemm = first
        launches = [(f"{driver}_gemm.log", 1)]
        for suffix, count in (("forward", 1), ("reverse-default", 2)):
            name = f"{driver}_{suffix}.log"
            group = (out / name).read_text().splitlines()
            assert group[-1] == "PASSED!"
            assert sum(line.startswith("RESULT ") for line in group) == count
            gemm += group
            launches.extend((name, i + 1) for i in range(count))
    else:
        assert gemm[-1] == "PASSED!"
    ids = [parse(line) for line in probe if line.startswith("PROBE ")]
    maps = [parse(line) for line in gemm if line.startswith("PLACEMENT ")]
    stages = [parse(line) for line in gemm if line.startswith("STAGES ")]
    results = [parse(line) for line in gemm if line.startswith("RESULT ")]
    assert all(len(items) == len(order) for items in (ids, maps, stages, results))
    for sequence, (expect, ident, mapping, stage, result) in enumerate(zip(order, ids, maps, stages, results), 1):
        assert expect == ident["requested"] == mapping["requested"]
        probe_ids = int(ident["cta0"]), int(ident["cta1"])
        producer, consumer = int(stage["core0"]), int(stage["core1"])
        assert all(core in (0, 1) for core in probe_ids) and ident["pass"] == "1"
        assert {producer, consumer} == {0, 1}
        if expect != "default":
            assert probe_ids == (producer, consumer) == tuple(map(int, expect.split(",")))
        assert int(stage["tiles0"]) == int(stage["tiles1"]) == 4
        assert int(stage[f"tcu{producer}"]) > 0 and int(stage[f"tcu{consumer}"]) == 0
        assert (result["M"], result["N"], result["K"], result["seed"]) == ("64", "128", "16", "1")
        core_cycles = int(result["cycles"]), int(result["cycles1"])
        assert min(core_cycles) > 0
        if driver == "simx":
            assert core_cycles[0] == core_cycles[1]
        assert all(int(result[field]) == 0 for field in ("errors", "slot_errors", "flag_errors"))
        assert sum(int(result[k]) for k in ("positive", "negative", "zero")) == 8192
        source_log, launch_in_process = launches[sequence - 1]
        rows.append(dict(driver=driver, source_log=source_log, launch_in_process=launch_in_process,
                         requested=expect, probe_cta0=probe_ids[0],
                         probe_cta1=probe_ids[1], gemm_core=producer, relu_core=consumer, checked_values=8192,
                         core0_mcycle=core_cycles[0], core1_mcycle=core_cycles[1], output_hash=result["output_hash"],
                         tcu0=int(stage["tcu0"]), tcu1=int(stage["tcu1"])))
assert len({r["output_hash"] for r in rows}) == 1
if rtl == "rtlsim_dpi" and any((out / f"{driver}_fused.log").exists() for driver in ("simx", rtl)):
    for driver in ("simx", rtl):
        lines = (out / f"{driver}_fused.log").read_text().splitlines()
        assert lines[-1] == "PASSED!"
        stage, = [parse(line) for line in lines if line.startswith("STAGES ")]
        result, = [parse(line) for line in lines if line.startswith("RESULT ")]
        assert {stage["core0"], stage["core1"]} == {"0", "1"}
        assert stage["tiles0"] == stage["tiles1"] == "2"
        assert stage["tcu0"] == stage["tcu1"] == "256"
        assert (result["mode"], result["M"], result["N"], result["K"], result["seed"]) == ("fused", "64", "128", "16", "1")
        assert all(int(result[key]) == 0 for key in ("errors", "slot_errors", "flag_errors"))
        assert sum(int(result[key]) for key in ("positive", "negative", "zero")) == 8192
        assert result["output_hash"] == rows[0]["output_hash"]
    print("Verified both ordinary fusion controls against the split output hash.")
with (out / f"system_{rtl}.csv").open("w", newline="") as stream:
    writer = csv.DictWriter(stream, fieldnames=rows[0])
    writer.writeheader()
    writer.writerows(rows)
print("Verified eight ID probes and eight CPU-checked GEMM–ReLU launches across two drivers.")

