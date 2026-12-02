"""Summarize kernel latency and use the same L2 handoff boundary for both models."""
import csv
from pathlib import Path
import sys


def read(out, name):
    with (out / name).open(newline="") as stream:
        return list(csv.DictReader(stream))


def main(out):
    rtl = read(out, "rtl_fence_windows.csv")
    simx = read(out, "simx_summary.csv")
    activity = read(out, "rtl_tcu_activity.csv")
    output = []
    for mode in ("fused", "split"):
        s, = [r for r in simx if r["mode"] == mode]
        r, = [r for r in rtl if r["mode"] == mode]
        data = [r for r in activity if r["mapping"] == mode]
        valid = {int(r["cycle"]) for r in data}
        issue = {int(r["cycle"]) for r in data if int(r["accepts"])}
        assert len(data) and min(valid) >= int(r["begin"]) and max(valid) < int(r["end"])
        assert sum(int(e["accepts"]) for e in data) == int(s["actual_wgmma_uops"]) == 512
        for backend, duration, fence, scan, issues, live, during_fence, during_scan in (
            ("RTL", r["duration"], r["either_fence"], r["any_l2_scan"], len(issue), len(valid),
             len({e["cycle"] for e in data if int(e["fence_mask"])}),
             len({e["cycle"] for e in data if int(e["scan_mask"])})),
            ("SimX", s["kernel_cycles"], s["either_fence"], s["scan_cycles"], s["any_wgmma_issue_cycles"],
             "", "", ""),
        ):
            output.append(dict(backend=backend, mapping=mode, device_cycles=duration, fence_union=fence,
                               l2_scan_union=scan, tensor_issue_ticks=issues, tensor_valid_ticks=live,
                               tensor_valid_while_fenced=during_fence, tensor_valid_while_scanning=during_scan))
    pairs = {b: read(out, fname) for b, fname in (("RTL", "rtl_mapping_overlap.csv"), ("SimX", "simx_overlap.csv"))}
    for row in output:
        matrix = pairs[row["backend"]]
        assert {(r["gemm_tile"], r["relu_tile"]) for r in matrix} == {(str(i), str(j)) for i in range(4) for j in range(4)}
        if row["mapping"] == "split":
            row["uops_during_another_tiles_consume"] = sum(int(r["l2_window_uops"]) for r in matrix
                                                            if r["gemm_tile"] != r["relu_tile"])
            row["uops_during_previous_tiles_consume"] = sum(int(r["l2_window_uops"]) for r in matrix
                                                              if int(r["gemm_tile"]) == int(r["relu_tile"])+1)
            # Single consumer processes one tile at a time, each producer tile has 128 arithmetic uops.
            assert all(sum(int(r["l2_window_uops"]) for r in matrix if int(r["gemm_tile"]) == i) <= 128 for i in range(4))
        else:
            row["uops_during_another_tiles_consume"] = row["uops_during_previous_tiles_consume"] = ""
    with (out / "mapping_comparison.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=output[0])
        writer.writeheader()
        writer.writerows(output)
    for row in output:
        print(row)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
