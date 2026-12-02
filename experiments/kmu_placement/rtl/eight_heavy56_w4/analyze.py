"""Compare four and eight working postprocess warps in the same paired-queue image."""
import argparse
from bisect import bisect_right
from collections import Counter
import gzip
import hashlib
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from batched_publish.analyze import fields, queue_handoffs, write
from eight_heavy56.analyze import check_core_log, check_host, fence_windows, fma_pcs
from eight_heavy56.reference import golden
from factorial_eight_fused.analyze import HASH_KEYS, decode, input_hashes, unique
from factorial_queue_eight.analyze import scan_spans
from factorial_queue_eight.run_rtl import hashes_from

METRICS = ("device_cycles", "any_l2_scan_cycles", "cycles_without_l2_scan", "scan_starts_per_bank",
           "fence0_starts", "fence1_starts", "fence0_cycles", "fence1_cycles", "both_fence_cycles",
           "scan_only_fence0", "scan_only_fence1", "scan_both_fences", "scan_neither_fence",
           "bank0_starts_fence0_only", "bank0_starts_fence1_only", "bank0_starts_both_fences",
           "bank0_starts_neither_fence", "wait0", "wait1", "l2_atomics", "simx_host_mcycle")


def simx_counter(result):
    count = int(result["cycles"])
    assert count == int(result["cycles1"]) > 0
    return count


def verify_handoffs(rtl, row):
    amos = [{k: int(v, 0) for k, v in fields(line).items()} for line in rtl if line.startswith("L2_AMO ")]
    rows = queue_handoffs(amos, row["launch_edge"], row["idle_edge"], row["mapping"], row["tiles"])
    for first, second in zip(rows[::2], rows[1::2]):
        assert first["ready_publish"] < second["ready_publish"]
        assert second["ready_read"] < first["ack_publish"] < second["ack_publish"]
    return rows


def scan_starts_by_fence(rtl, row):
    """Assign newly started bank-0 sweeps to the fence state at that edge."""
    begin, end = row["launch_edge"], row["idle_edge"]
    locks = [[], []]
    starts = []
    for line in rtl:
        if line.startswith("FENCE "):
            _, tick, core, state = line.split()
            history = locks[int(core)]
            if not history or history[-1][1] != int(state):
                history.append((int(tick), int(state)))
        elif line.startswith("SCAN "):
            _, tick, bank, state = line.split()
            if bank == "0" and state == "3" and begin <= int(tick) < end:
                starts.append(int(tick))
    assert all(history and history[0][0] <= begin for history in locks)
    counts = Counter()
    for tick in starts:
        # Include transitions on this very edge, independent of line order.
        state = tuple(h[bisect_right(h, (tick, 1))-1][1] for h in locks)
        counts[state] += 1
    assert sum(counts.values()) == row["bank0_scan_starts"]
    return dict(bank0_starts_fence0_only=counts[1,0], bank0_starts_fence1_only=counts[0,1],
                bank0_starts_both_fences=counts[1,1], bank0_starts_neither_fence=counts[0,0])


def fence_roles(out, rtl, row, window):
    """Bind each lock rising edge to the accepted fence PC on that core and edge."""
    begin, end = row["launch_edge"], row["idle_edge"]
    spans, starts = scan_spans(rtl, begin, end)
    ops = {}
    with gzip.open(out/"kernel.dump.gz", "rt") as stream:
        for line in stream:
            words = line.split()
            if len(words) >= 3 and words[0].endswith(":") and len(words[1]) == 8:
                try:
                    ops[int(words[0][:-1], 16)] = (words[1], words[2])
                except ValueError:
                    continue
    pcs = {pc for pc, op in ops.items() if op == ("0ff0000f", "fence")}
    # Additional activation specializations in the image can each own fence PCs.
    # The per-role counts below validate the dynamically selected path.
    assert pcs
    requests = {}
    with gzip.open(out/f"core_{row['mapping']}.log.gz", "rt") as stream:
        for line in stream:
            if line.startswith("CORE event=lsu "):
                event = fields(line)
                core, pc, tick = int(event["core"]), int(event["pc"], 16), int(event["cycle"])
                if pc in pcs:
                    assert begin <= tick < end and (core, tick) not in requests
                    requests[core, tick] = pc

    totals = {}
    opened = {}
    for line in rtl:
        if not line.startswith("FENCE "):
            continue
        tick, core, value = map(int, line.split()[1:])
        if tick < begin:
            continue
        assert tick < end
        if value:
            assert core not in opened
            opened[core] = tick, requests.pop((core, tick))
            continue
        left, pc = opened.pop(core)
        if core == 0:
            role = "producer_publish"
        elif ops[pc-4][1] == "vx_bar":
            role = "consumer_acquire"
        else:
            assert ops[pc+4][1] == "vx_bar"
            role = "consumer_release"
        if role not in totals:
            totals[role] = dict(mapping=row["mapping"], core=core, role=role, fence_pc=f"{pc:08x}",
                                fence_starts=0, lock_cycles=0, scan_cycles=0, bank0_scan_starts=0)
        acc = totals[role]
        assert acc["fence_pc"] == f"{pc:08x}"
        acc["fence_starts"] += 1
        acc["lock_cycles"] += tick-left
        acc["scan_cycles"] += sum(max(0, min(tick, b)-max(left, a)) for a,b in spans)
        acc["bank0_scan_starts"] += sum(left <= t < tick for t in starts)

    assert not opened and not requests
    warps = row["post_warps"]
    assert totals["producer_publish"]["fence_starts"] == 4*(row["tiles"]//2)
    assert totals["consumer_acquire"]["fence_starts"] == warps*row["tiles"]
    assert totals["consumer_release"]["fence_starts"] == warps*(row["tiles"]//2)
    for core in (0, 1):
        records = [r for r in totals.values() if r["core"] == core]
        assert sum(r["lock_cycles"] for r in records) == window[f"fence{core}_cycles"]
        assert sum(r["scan_cycles"] for r in records) == window[f"scan_only_fence{core}"]+window["scan_both_fences"]
        assert sum(r["bank0_scan_starts"] for r in records) == (
            window[f"bank0_starts_fence{core}_only"]+window["bank0_starts_both_fences"])
    return list(totals.values())


def measure_run(out, label, warps, rtl, sim_result, fma_words):
    row = decode(rtl, label)
    window = fence_windows(rtl, "heavy", row)
    window.update(scan_starts_by_fence(rtl, row))
    lanes, pcs = check_core_log(out, label, rtl, row["launch_edge"], row["idle_edge"], fma_words)
    row.update(post_warps=warps, block_threads=256, fma_core0=lanes[0], fma_core1=lanes[1],
               warp_fma_commits_during_fence0=sum(p["warp_commits_during_fence0"] for p in pcs),
               warp_fma_commits_during_fence1=sum(p["warp_commits_during_fence1"] for p in pcs),
               simx_host_mcycle=simx_counter(sim_result))
    roles = fence_roles(out, rtl, row, window)
    # decode() verifies equal sweep counts on all four banks.
    row["scan_starts_per_bank"] = row.pop("bank0_scan_starts")
    return row, window, roles, pcs, verify_handoffs(rtl, row)


def main(out, old, *, widths=(4, 8), old_mode="pp", app_name="spatial_gemm_eight_heavy56_w4",
         same_device_as_control=False):
    narrow, wide = widths
    assert 0 < narrow < wide
    narrow_label, wide_label = (f"w{n}" for n in widths)
    reference = golden()
    gold_rows = [tuple(map(int, line.split())) for line in (out/"gold.txt").read_text().splitlines()[1:]]
    assert gold_rows == reference
    manifest = hashes_from(out/"images.sha256")
    app = app_name + "/"
    assembly = gzip.decompress((out/"kernel.dump.gz").read_bytes())
    assert hashlib.sha256(assembly).hexdigest() == manifest[app+"kernel.dump"]
    fma_words = fma_pcs(out)

    # The earlier binary is a separate control for layout and host-code changes.
    old_rtl = (old/f"rtl_{old_mode}.log").read_text().splitlines()
    old_simx = (old/f"simx_{old_mode}.log").read_text().splitlines()
    check_host(old_rtl, old_mode, reference, post_warps=wide)
    old_result, _ = check_host(old_simx, old_mode, reference, post_warps=wide)
    historical = decode(old_rtl, old_mode)
    historical.update(fence_windows(old_rtl, "heavy", historical),
                      simx_host_mcycle=simx_counter(old_result))
    historical.update(scan_starts_by_fence(old_rtl, historical))
    rtl_inputs, simx_inputs = input_hashes(old_rtl), input_hashes(old_simx)
    if same_device_as_control:
        assert manifest[app+"kernel.vxbin"] == rtl_inputs["kernel_sha256"] == simx_inputs["kernel_sha256"]
        assert gzip.decompress((old/"kernel.dump.gz").read_bytes()) == assembly

    summaries, handoffs, fmas, windows, roles = [], [], [], [], []
    bindings = []
    for warps in widths:
        label = f"w{warps}"
        rtl = (out/f"rtl_{label}.log").read_text().splitlines()
        simx = (out/f"simx_{label}.log").read_text().splitlines()
        check_host(rtl, label, reference, post_warps=warps)
        sim_result, _ = check_host(simx, label, reference, post_warps=warps)
        for run in (rtl, simx):
            assert fields(unique(run, "LAUNCH "))["block_threads"] == "256"
            assert unique(run, "ADDR ") == unique(old_rtl, "ADDR ")
        rb, sb = input_hashes(rtl), input_hashes(simx)
        assert set(rb) == HASH_KEYS and set(sb) == set(simx_inputs)
        for key in ("observer_sha256", "config_sha256"):
            assert rb[key] == rtl_inputs[key]
        for key in ("simx_sha256", "simx_config_sha256"):
            assert sb[key] == simx_inputs[key]
        for key, name in (("kernel_sha256", "kernel.vxbin"), ("host_sha256", "spatial_gemm")):
            assert rb[key] == sb[key] == manifest[app+name]
        assert unique(rtl, "CONFIGS:") == unique(old_rtl, "CONFIGS:")
        bindings.append((rb, sb))

        row, window, run_roles, pcs, run_handoffs = measure_run(out, label, warps, rtl, sim_result, fma_words)
        roles.extend(run_roles)
        summaries.append(row)
        windows.append(window)
        fmas.extend(pcs)
        handoffs.extend(run_handoffs)
    assert bindings[0] == bindings[1]

    historical["scan_starts_per_bank"] = historical["bank0_scan_starts"]
    narrow_stats, wide_stats = [summary | window for summary, window in zip(summaries, windows)]
    effects, control = [], []
    for metric in METRICS:
        low, high, previous = narrow_stats[metric], wide_stats[metric], historical[metric]
        effects.append({"metric": metric, narrow_label: low, wide_label: high,
                        f"{wide_label}_minus_{narrow_label}": high-low,
                        f"pct_saved_vs_{wide_label}": 100*(high-low)/high if high else ""})
        control.append({"metric": metric, f"old_{wide_label}": previous, f"new_{wide_label}": high,
                        "new_minus_old": high-previous,
                        "pct_change_from_old": 100*(high-previous)/previous if previous else ""})
    previous_build = rtl_inputs | simx_inputs
    current_build = bindings[1][0] | bindings[1][1]
    for name in sorted(previous_build):
        control.append({"metric": name, f"old_{wide_label}": previous_build[name],
                        f"new_{wide_label}": current_build[name], "new_minus_old": "",
                        "pct_change_from_old": ""})
    saved = wide_stats["device_cycles"]-narrow_stats["device_cycles"]
    scan_saved = wide_stats["any_l2_scan_cycles"]-narrow_stats["any_l2_scan_cycles"]
    other_saved = wide_stats["cycles_without_l2_scan"]-narrow_stats["cycles_without_l2_scan"]
    assert saved == scan_saved+other_saved

    write(out/"summary.csv", summaries)
    write(out/"effects.csv", effects)
    write(out/f"{wide_label}_control.csv", control)
    write(out/"fma_commits.csv", fmas)
    write(out/"fence_windows.csv", windows)
    write(out/"fence_roles.csv", roles)
    write(out/"handoffs.csv", handoffs)
    print(f"Launch to idle: W{narrow} {narrow_stats['device_cycles']:,}, W{wide} {wide_stats['device_cycles']:,} cycles.")
    print(f"W{wide} minus W{narrow}: {saved:,} = {scan_saved:,} scan + {other_saved:,} outside scan.")
    print(f"Previous-image W{wide}: {historical['device_cycles']:,} cycles.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", nargs="?", type=Path, default=HERE/"results")
    p.add_argument("--old", type=Path, default=HERE.parent/"eight_heavy56/results")
    args = p.parse_args()
    main(args.out, args.old)
