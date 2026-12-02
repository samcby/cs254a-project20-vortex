"""Compare four vs eight independent outputs per lane with matched two- and four-warp controls."""
import argparse
import gzip
import hashlib
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from batched_publish.analyze import write
from eight_heavy56.analyze import check_host, fma_pcs
from eight_heavy56.reference import golden
from eight_heavy56_w4.analyze import METRICS, measure_run
from factorial_eight_fused.analyze import HASH_KEYS, input_hashes, unique
from factorial_queue_eight.run_rtl import hashes_from

CASES = (("w2e4", 2, 4), ("w2e8", 2, 8), ("w4e4", 4, 4))


def image(folder, app, gold):
    assert [tuple(map(int, line.split())) for line in (folder/"gold.txt").read_text().splitlines()[1:]] == gold
    manifest = hashes_from(folder/"images.sha256")
    assembly = gzip.decompress((folder/"kernel.dump.gz").read_bytes())
    assert hashlib.sha256(assembly).hexdigest() == manifest[f"{app}/kernel.dump"]
    return manifest[f"{app}/spatial_gemm"], manifest[f"{app}/kernel.vxbin"]


def read_run(folder, label, warps, elements, binaries, gold, fma_words, *, batch_tag):
    rtl = (folder/f"rtl_{label}.log").read_text().splitlines()
    simx = (folder/f"simx_{label}.log").read_text().splitlines()
    check_host(rtl, label, gold, post_warps=warps)
    sim_result, _ = check_host(simx, label, gold, post_warps=warps)
    rb, sb = input_hashes(rtl), input_hashes(simx)
    assert set(rb) == HASH_KEYS
    assert set(sb) == {"kernel_sha256", "host_sha256", "simx_sha256", "simx_config_sha256"}
    for lines, binding in ((rtl, rb), (simx, sb)):
        assert (binding["host_sha256"], binding["kernel_sha256"]) == binaries
        assert unique(lines, "LAUNCH ") == "LAUNCH block_threads=256"
        if batch_tag:
            assert unique(lines, "BATCH ") == f"BATCH elements_per_lane={elements}"
    addr = unique(rtl, "ADDR ")
    assert addr == unique(simx, "ADDR ")
    hardware = (rb["observer_sha256"], rb["config_sha256"], sb["simx_sha256"],
                sb["simx_config_sha256"], unique(rtl, "CONFIGS:"), addr)
    row, window, roles, fmas, handoffs = measure_run(folder, label, warps, rtl, sim_result, fma_words)
    row["elements_per_lane"] = elements
    # The loop body contains one FMADD.S per concurrently carried output. Check
    # the executed PCs rather than counting every specialization in the ELF.
    assert len(fmas) == elements
    assert all(r["core"] == 1 and r["warp_commits"] * elements == 28672 for r in fmas)
    return hardware, row, window, roles, fmas, handoffs


def main(out, previous):
    gold = golden()
    current_image = image(out, "spatial_gemm_eight_heavy56_ilp", gold)
    old_image = image(previous, "spatial_gemm_eight_heavy56_w2", gold)
    fma_words, old_words = fma_pcs(out), fma_pcs(previous)

    hardware_ids = set()
    summaries, windows, roles, fmas, handoffs = [], [], [], [], []
    stats = {}
    for label, warps, elements in CASES:
        hw, row, window, by_role, by_pc, queue = read_run(
            out, label, warps, elements, current_image, gold, fma_words, batch_tag=True)
        hardware_ids.add(hw)
        summaries.append(row)
        windows.append(window)
        roles.extend(by_role)
        fmas.extend(by_pc)
        handoffs.extend(queue)
        stats[label] = row | window

    # Compare only runs from the common image for the experimental result.
    effects = []
    candidate = stats["w2e8"]
    for baseline in ("w2e4", "w4e4"):
        ref = stats[baseline]
        assert candidate["device_cycles"] - ref["device_cycles"] == (
            candidate["any_l2_scan_cycles"] - ref["any_l2_scan_cycles"] +
            candidate["cycles_without_l2_scan"] - ref["cycles_without_l2_scan"])
        for metric in METRICS:
            delta = candidate[metric] - ref[metric]
            effects.append(dict(baseline=baseline, candidate="w2e8", metric=metric,
                                baseline_value=ref[metric], candidate_value=candidate[metric],
                                candidate_minus_baseline=delta,
                                change_percent=100*delta/ref[metric] if ref[metric] else ""))

    # A separate old-image replay quantifies any layout effect on each E4 control.
    controls = []
    for label, warps in (("w2e4", 2), ("w4e4", 4)):
        hw, old, window, *_ = read_run(previous, f"w{warps}", warps, 4,
                                       old_image, gold, old_words, batch_tag=False)
        hardware_ids.add(hw)
        old = old | window
        new = stats[label]
        for metric in METRICS:
            controls.append(dict(mapping=label, metric=metric, prior=old[metric], current=new[metric],
                                 current_minus_prior=new[metric]-old[metric]))
    assert len(hardware_ids) == 1
    for filename, rows in (("summary", summaries), ("effects", effects), ("controls", controls),
                           ("fence_windows", windows), ("fence_roles", roles), ("fma_commits", fmas),
                           ("handoffs", handoffs)):
        write(out/f"{filename}.csv", rows)
    for row in summaries:
        print(f"{row['mapping']}: {row['device_cycles']:,} launch-to-idle cycles, "
              f"{row['any_l2_scan_cycles']:,} scanning, {row['cycles_without_l2_scan']:,} outside scans.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path, nargs="?", default=HERE/"results")
    p.add_argument("--previous", type=Path, default=HERE.parent/"eight_heavy56_w2/results")
    args = p.parse_args()
    main(args.out, args.previous)
