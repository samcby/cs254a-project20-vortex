"""Check the heavy eight-tile launch, count retired FMA instructions and compare queue costs."""
import argparse
from bisect import bisect_right
from collections import Counter
import csv
import gzip
import hashlib
from itertools import groupby
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from batched_publish.analyze import fields, queue_handoffs, write
from factorial_eight_fused.analyze import HASH_KEYS, decode, input_hashes, unique
from factorial_queue_eight.run_rtl import hashes_from
from eight_heavy56.reference import golden

POLICIES = ("fused", "pp")
TILES, ROUNDS, LANES = 8, 56, 32


def check_host(lines, mode, reference, *, post_warps=None):
    fused = mode == "fused"
    flags = "0,0" if fused else "7,8"
    assert lines[-1] == "PASSED!" and unique(lines, "FLAGS ") == f"FLAGS ready={flags} ack={flags}"
    assert unique(lines, "PLACEMENT ") == "PLACEMENT requested=" + ("default" if fused else "0,1")
    heavy = fields(unique(lines, "HEAVY "))
    if post_warps is None:
        post_warps = 4 if fused else 8
    assert int(heavy["fmas_per_element"]) == ROUNDS and int(heavy["post_warps"]) == post_warps
    stage = {k: int(v) for k, v in fields(unique(lines, "STAGES ")).items()}
    tile_groups = (4, 4) if fused else (8, 8)
    tcu = (8192, 8192) if fused else (16384, 0)
    assert (stage["core0"], stage["core1"]) == (0, 1)
    assert (stage["tiles0"], stage["tiles1"]) == tile_groups and (stage["tcu0"], stage["tcu1"]) == tcu
    if fused:
        assert stage["wait0"] == stage["wait1"] == 0
    r = fields(unique(lines, "RESULT "))
    assert r["mode"] == ("fused" if fused else "split")
    for k, v in dict(M=128, N=128, K=256, seed=1, errors=0, slot_errors=0, flag_errors=0,
                     output_hash=reference[1][1]).items():
        assert int(r[k]) == v, (mode, k, r[k], v)
    assert tuple(int(r[k]) for k in ("positive", "negative", "zero")) == reference[1][2:]
    prefix = fields(unique(lines, "PREFIX "))
    assert (int(prefix["elements"]), int(prefix["output_hash"])) == reference[0][:2]
    return r, stage


def fma_pcs(out):
    # Identify genuine FMADD.S machine words in the archived ELF disassembly;
    # the loop carries its previous result in the same register (rd == rs1).
    result = {}
    pattern = re.compile(r"^\s*([a-f0-9]+):\s+([a-f0-9]{8})\s+fmadd\.s\s+(.+)$")
    with gzip.open(out/"kernel.dump.gz", "rt") as stream:
        for line in stream:
            match = pattern.match(line)
            if match:
                pc, word, _ = match.groups()
                word = int(word, 16)
                assert (word & 127) == 0x43 and ((word >> 25) & 3) == 0
                result[pc] = word
    assert result
    return result


def check_core_log(out, mode, compact, start, stop, fma_words):
    fmas, during_fence0, during_fence1 = Counter(), Counter(), Counter()
    fence_ticks = [[], []]
    for line in compact:
        if line.startswith("FENCE "):
            _, tick, core, state = line.split()
            edges = fence_ticks[int(core)]
            # The initial unlocked sample is not a transition. Each following
            # edge toggles the half-open lock state for that core.
            if len(edges) % 2 != int(state):
                edges.append(int(tick))
    compact_iter = iter(compact)
    with gzip.open(out/f"core_{mode}.log.gz", "rt") as stream:
        for line in stream:
            if not line.startswith("CORE "):
                assert line.rstrip("\r\n") == next(compact_iter)
            elif line.startswith("CORE event=commit "):
                e = fields(line)
                if e["pc"] in fma_words:
                    word = fma_words[e["pc"]]
                    assert ((word >> 7) & 31) == ((word >> 15) & 31), (mode, e["pc"])
                    tick = int(e["cycle"])
                    assert start <= tick < stop and e["wb"] == "1"
                    mask = int(e["mask"], 16)
                    assert mask == (1 << LANES)-1, (mode, e["pc"], e["mask"])
                    key = int(e["core"]), e["pc"]
                    fmas[key] += 1
                    during_fence0[key] += bisect_right(fence_ticks[0], tick) % 2
                    during_fence1[key] += bisect_right(fence_ticks[1], tick) % 2
    assert next(compact_iter, None) is None
    commits = [sum(v for (core, _), v in fmas.items() if core == i) for i in (0, 1)]
    per_core = [8192*ROUNDS, 8192*ROUNDS] if mode == "fused" else [0, 16384*ROUNDS]
    assert [v*LANES for v in commits] == per_core
    rows = [dict(mapping=mode, core=core, pc=pc, instruction=f"{fma_words[pc]:08x}",
                 warp_commits=count, lane_fmas=count*LANES,
                 warp_commits_during_fence0=during_fence0[core,pc], warp_commits_during_fence1=during_fence1[core,pc])
            for (core, pc), count in sorted(fmas.items())]
    return per_core, rows


def fence_windows(lines, name, stats):
    """Integrate disjoint lock/scan states, changing every signal on a common edge together."""
    begin, end = stats["launch_edge"], stats["idle_edge"]
    events = []
    for line in lines:
        if line.startswith(("SCAN ", "FENCE ")):
            label, clock, unit, value = line.split()
            events.append((int(clock), label, int(unit), int(value)))
    assert all(a[0] <= b[0] for a, b in zip(events, events[1:]))
    lock, banks, edges = [None]*2, [None]*4, [0, 0]
    states = Counter()
    previous = begin
    for tick, changes in groupby(events, key=lambda event: event[0]):
        if tick > begin:
            assert None not in lock+banks
            states[lock[0], lock[1], 3 in banks] += min(tick, end)-previous
            previous = min(tick, end)
        if tick >= end:
            break
        for _, label, unit, value in changes:
            if label == "FENCE":
                if begin <= tick and lock[unit] == 0 and value == 1:
                    edges[unit] += 1
                lock[unit] = value
            else:
                banks[unit] = value
    if previous < end:
        states[lock[0], lock[1], 3 in banks] += end-previous
    assert sum(states.values()) == stats["device_cycles"]
    assert sum(n for (a,b,s),n in states.items() if s) == stats["any_l2_scan_cycles"]
    assert sum(n for (a,b,s),n in states.items() if a or b) == stats["any_fence_cycles"]
    assert sum(n for (a,b,s),n in states.items() if s and (a or b)) == stats["fence_and_scan_cycles"]
    return dict(workload=name, mapping=stats["mapping"], fence0_starts=edges[0], fence1_starts=edges[1],
                fence0_cycles=sum(n for (a,b,s),n in states.items() if a),
                fence1_cycles=sum(n for (a,b,s),n in states.items() if b),
                both_fence_cycles=sum(n for (a,b,s),n in states.items() if a and b),
                scan_only_fence0=states[1,0,True], scan_only_fence1=states[0,1,True],
                scan_both_fences=states[1,1,True], scan_neither_fence=states[0,0,True])


def main(out, light, light_pp):
    reference = golden()
    gold_rows = [tuple(map(int, line.split())) for line in (out/"gold.txt").read_text().splitlines()[1:]]
    assert gold_rows == reference
    manifest = hashes_from(out/"images.sha256")
    old_rtl = (light/"rtl_fused.log").read_text().splitlines()
    old_provenance = input_hashes(old_rtl)
    with (light/"comparison.csv").open(newline="") as stream:
        old = {r["mapping"]: r for r in csv.DictReader(stream)}
    insns = gzip.decompress((out/"kernel.dump.gz").read_bytes())
    assert hashlib.sha256(insns).hexdigest() == manifest["spatial_gemm_eight_heavy56/kernel.dump"]
    fma_words = fma_pcs(out)
    comparison, fmas, sim, bindings, sim_bindings, windows = [], [], [], [], [], []
    addresses = []
    for mode in POLICIES:
        rtl = (out/f"rtl_{mode}.log").read_text().splitlines()
        simx = (out/f"simx_{mode}.log").read_text().splitlines()
        check_host(rtl, mode, reference)
        sim_result, stage = check_host(simx, mode, reference)
        rb, sb = input_hashes(rtl), input_hashes(simx)
        assert set(rb) == HASH_KEYS
        assert set(sb) == {"host_sha256", "kernel_sha256", "simx_sha256", "simx_config_sha256"}
        assert unique(rtl, "ADDR ") == unique(simx, "ADDR ")
        addresses.append(unique(rtl, "ADDR "))
        for k in ("observer_sha256", "config_sha256"):
            assert rb[k] == old_provenance[k]
        for k, filename in (("kernel_sha256", "kernel.vxbin"), ("host_sha256", "spatial_gemm")):
            assert rb[k] == sb[k] == manifest["spatial_gemm_eight_heavy56/"+filename]
        assert unique(rtl, "CONFIGS:") == unique(old_rtl, "CONFIGS:")
        bindings.append(rb)
        sim_bindings.append(sb)
        row = decode(rtl, mode)
        light_data = old_rtl if mode == "fused" else (light_pp/"rtl_pp.log").read_text().splitlines()
        assert input_hashes(light_data)["observer_sha256"] == rb["observer_sha256"]
        old_stats = {k: (v if k == "mapping" else int(v)) for k,v in old[mode].items()
                     if k in ("mapping", "launch_edge", "idle_edge", "device_cycles", "any_l2_scan_cycles",
                              "any_fence_cycles", "fence_and_scan_cycles")}
        windows.extend([fence_windows(light_data, "light", old_stats), fence_windows(rtl, "heavy", row)])
        lane_counts, detail = check_core_log(out, mode, rtl, row["launch_edge"], row["idle_edge"], fma_words)
        row.update(fma_core0=lane_counts[0], fma_core1=lane_counts[1])
        fmas.extend(detail)
        comparison.append(row)
        # SimX's host reads both MCYCLE CSRs before launch and after event wait.
        # They include later runtime ticks beyond the kernel execution window.
        assert int(sim_result["cycles"]) == int(sim_result["cycles1"]) > 0
        sim.append(dict(mapping=mode, host_mcycle0=int(sim_result["cycles"]),
                        host_mcycle1=int(sim_result["cycles1"]), wait0=stage["wait0"],
                        wait1=stage["wait1"], tcu0=stage["tcu0"], tcu1=stage["tcu1"]))
        if mode == "pp":
            amos = [{k: int(v, 0) for k, v in fields(s).items()} for s in rtl if s.startswith("L2_AMO ")]
            handoffs = queue_handoffs(amos, row["launch_edge"], row["idle_edge"], mode, TILES)
            for a, b in zip(handoffs[::2], handoffs[1::2]):
                assert a["ready_publish"] < b["ready_publish"] and b["ready_read"] < a["ack_publish"] < b["ack_publish"]
    assert addresses[0] == addresses[1]
    assert bindings[0] == bindings[1] and sim_bindings[0] == sim_bindings[1]
    base, pp = comparison
    delta = pp["device_cycles"]-base["device_cycles"]
    scan = pp["any_l2_scan_cycles"]-base["any_l2_scan_cycles"]
    other = pp["cycles_without_l2_scan"]-base["cycles_without_l2_scan"]
    assert delta == scan+other
    old_ratio = int(old["pp"]["device_cycles"])/int(old["fused"]["device_cycles"])
    ratio = pp["device_cycles"]/base["device_cycles"]
    gap = dict(pp_minus_fused_cycles=delta, pp_minus_fused_scan_cycles=scan, pp_minus_fused_non_scan_cycles=other,
               pp_to_fused_ratio=ratio, light_pp_to_fused_ratio=old_ratio,
               simx_host_mcycle_pp_to_fused_ratio=sim[1]["host_mcycle0"]/sim[0]["host_mcycle0"])
    write(out/"comparison.csv", comparison)
    write(out/"gap.csv", [gap])
    write(out/"simx_counters.csv", sim)
    write(out/"fma_commits.csv", fmas)
    write(out/"handoffs.csv", handoffs)
    write(out/"fence_windows.csv", windows)
    print(f"Validated {ROUNDS*16384:,} active-lane FMAs per mapping and six PP reuse acknowledgements.")
    print(f"Device cycles: fused={base['device_cycles']}, PP={pp['device_cycles']}; ratio {ratio:.4f}")
    print(f"PP minus fused: {delta} = {scan} scan + {other} non-scan")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", nargs="?", type=Path, default=HERE/"results")
    p.add_argument("--light", type=Path, default=HERE.parent/"factorial_eight_fused/results")
    p.add_argument("--light-pp", type=Path, default=HERE.parent/"factorial_queue_eight/results")
    args = p.parse_args()
    main(args.out, args.light, args.light_pp)
