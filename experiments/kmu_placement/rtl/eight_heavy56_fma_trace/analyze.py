"""Match dynamic FMAs across RTL stages and measure same-slot cadence and single-instruction latency."""
import argparse
from collections import Counter, defaultdict
import csv
import gzip
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from batched_publish.slot_reuse import fields
from eight_heavy56_ilp.analyze import CASES
from eight_heavy56_ilp.loop_activity import instructions
from gemm_trace.core_overlap import write_rows


def case_row(directory, name, mode):
    with (directory / name).open(newline="") as stream:
        row, = (r for r in csv.DictReader(stream) if r["mapping"] == mode)
    return row


def verify_inputs(out, previous, mode, summary):
    result = json.loads((out/f"verify_{mode}.json").read_text())
    assert result["case"] == mode
    for name in ("launch_edge", "idle_edge", "device_cycles"):
        assert result[name] == int(summary[name]), (mode, name)
    prior_hashes = {}
    with (previous/f"rtl_{mode}.log").open() as old:
        for line in old:
            if line.startswith("INPUT "):
                key, = fields(line)
                prior_hashes[key.removesuffix("_sha256")] = fields(line)[key]
    new = result["inputs"]
    assert all(new[k] == prior_hashes[k] for k in ("kernel","host","config"))
    assert new["baseline_observer"] == prior_hashes["observer"] and new["observer"] != new["baseline_observer"]
    probe = out/f"fma_{mode}.log.gz"
    assert hashlib.sha256(probe.read_bytes()).hexdigest() == result["probe_sha256"], mode
    original = previous/f"core_{mode}.log.gz"
    assert hashlib.sha256(original.read_bytes()).hexdigest() == result["baseline_trace_sha256"], mode
    readback = result["readback"]
    assert readback[-1] == "PASSED!" and "FLAGS ready=7,8 ack=7,8" in readback
    result_line, = (line for line in readback if line.startswith("RESULT "))
    completed = fields(result_line)
    assert completed["output_hash"] == summary["output_hash"]
    assert all(completed[name] == "0" for name in ("errors","slot_errors","flag_errors"))
    return result


def retirements(previous, insns, mode, warps, elements):
    """Keep the physical slot, PC, and per-PC occurrence index from the verified full trace."""
    summary = case_row(previous, "summary.csv", mode)
    begin, end = int(summary["launch_edge"]), int(summary["idle_edge"])
    assert end - begin == int(summary["device_cycles"])
    pcs = {pc for pc, (_, op, _) in insns.items() if op == "fmadd.s"}
    per_slot = defaultdict(list)
    with gzip.open(previous / f"core_{mode}.log.gz", "rt") as stream:
        for line in stream:
            if not line.startswith("CORE event=commit ") or " core=1 " not in line:
                continue
            e = fields(line)
            pc = int(e["pc"], 16)
            if pc in pcs:
                tick, slot = int(e["cycle"]), int(e["slot"])
                assert begin <= tick < end and e["wb"] == "1" and int(e["mask"],16) == 0xffffffff
                per_slot[slot].append((pc, tick))
    order = sorted({pc for events in per_slot.values() for pc,_ in events})
    assert len(order) == elements and len(per_slot) == warps
    assert sum(map(len, per_slot.values())) == 28672
    assert int(summary["fma_core1"]) == 32*28672 and int(summary["fma_core0"]) == 0
    group = order * 56
    for events in per_slot.values():
        assert len(events) % len(group) == 0
        assert all(t < u for (_,t),(_,u) in zip(events, events[1:]))
        assert [pc for pc,_ in events] == group * (len(events)//len(group))
    return summary, per_slot


def distribution(hist):
    n = sum(hist.values())
    assert n and min(hist) >= 0
    def percentile(percent):
        target = (n*percent+99)//100
        seen = 0
        for x in sorted(hist):
            seen += hist[x]
            if seen >= target:
                return x
    total = sum(x*count for x,count in hist.items())
    return dict(samples=n, cycle_sum=total, mean_cycles=round(total/n, 6),
                min_cycles=min(hist), p50_cycles=percentile(50), p95_cycles=percentile(95),
                p99_cycles=percentile(99), max_cycles=max(hist))


def measure_times(mode, instantiated, stages, elements):
    """Measure only adjacent FMAs in the same slot and batch for the cadence statistic."""
    gaps, lags = defaultdict(Counter), defaultdict(Counter)
    subspans = list(zip(stages, stages[1:]))
    spans = subspans + [(stages[0], stages[-1]), ("head","issue"), ("issue","fpu_accept"), ("issue","retire")]
    for stream in instantiated.values():
        for i, record in enumerate(stream):
            for start, stop in spans:
                delta = record[stop] - record[start]
                assert delta >= 0, (mode, record["pc"], start, stop, delta)
                lags[start, stop][delta] += 1
            if i % (56*elements) == 0:
                continue
            prior = stream[i-1]
            if prior["pc"] > record["pc"]:
                kind = "loop_backedge"
            elif prior["pc"]+4 == record["pc"]:
                kind = "contiguous_pc"
            else:
                kind = "intervening_instruction"
            for stage in stages:
                delta = record[stage]-prior[stage]
                assert delta >= 0, (mode, stage, record, prior)
                gaps[stage, "all"][delta] += 1
                gaps[stage, kind][delta] += 1
    expected_pairs = 28672-28672//(56*elements)
    cadence = []
    for (stage, kind), hist in gaps.items():
        row = dict(mapping=mode, stage=stage, adjacent_pair=kind, **distribution(hist))
        if kind == "all":
            assert row["samples"] == expected_pairs
        cadence.append(row)
    latency = []
    for (start, stop), hist in lags.items():
        row = dict(mapping=mode, start=start, stop=stop,
                   span_type="adjacent" if (start,stop) in subspans else "combined", **distribution(hist))
        assert row["samples"] == 28672
        latency.append(row)
    assert (sum(r["cycle_sum"] for r in latency if r["span_type"] == "adjacent")
            == sum(n*t for t,n in lags[stages[0],stages[-1]].items()))
    return cadence, latency


def aggregate_rate(mode, instantiated, stages, elements):
    """Count overlapping per-slot FMA-batch spans once when reporting core-wide rates."""
    result = []
    batch_width = 56*elements
    for stage in stages:
        spans = []
        counts = Counter()
        for stream in instantiated.values():
            counts.update(row[stage] for row in stream)
            for i in range(0,len(stream),batch_width):
                spans.append((stream[i][stage], stream[i+batch_width-1][stage]+1))
        merged = []
        for left, right in sorted(spans):
            if merged and left <= merged[-1][1]:
                merged[-1] = merged[-1][0], max(right,merged[-1][1])
            else:
                merged.append((left, right))
        duration = sum(b-a for a,b in merged)
        assert sum(counts.values()) == 28672 and duration >= len(counts)
        result.append(dict(mapping=mode,stage=stage,instructions=28672,issue_slots=len(instantiated),
                           group_span_union_cycles=duration,distinct_event_cycles=len(counts),
                           max_events_same_cycle=max(counts.values()),
                           group_span_cycles_per_warp_fma=round(duration/28672,6)))
    return result


def match_events(mode, reference, stage_events, stages):
    """Within each slot and stage, require the same PC sequence as the full retired FMA trace."""
    timelines = {}
    for slot, retired in sorted(reference.items()):
        timeline = [dict(pc=pc, retire=tick) for pc,tick in retired]
        for stage in stages:
            if stage == "retire":
                continue
            events = stage_events[stage,slot]
            assert len(events) == len(timeline), (mode, stage, slot, len(events), len(timeline))
            for (pc, tick), row in zip(events, timeline):
                assert pc == row["pc"], (mode, stage, slot, hex(pc), hex(row["pc"]))
                row[stage] = tick
        timelines[slot] = timeline
    assert set(stage_events) == {(stage,slot) for slot in reference for stage in stages if stage != "retire"}
    return timelines


def read_probe(out, mode, reference, validation, front_stages):
    """Collapse consecutive valid samples at the same PC into one dynamic instruction.

    On each selected slot all consecutive FMA PCs differ, including at batch
    boundaries. Complete ordered streams and masks are checked against retirement.
    """
    expected_pcs = {pc for seq in reference.values() for pc,_ in seq}
    milestones = defaultdict(list)
    head_counts = defaultdict(list)
    held = {}
    head_states = Counter()
    input_states = Counter()
    previous_tick = -1
    line_count = 0
    with gzip.open(out/f"fma_{mode}.log.gz", "rt") as stream:
        for line in stream:
            line_count += 1
            assert line.startswith("FMA ")
            e = fields(line)
            stage, tick = e["stage"], int(e["cycle"])
            assert e["core"] == "1"
            pc, slot, wid = int(e["pc"],16), int(e["slot"]), int(e["wid"])
            assert slot == wid % 4
            assert tick >= previous_tick
            previous_tick = tick
            if pc not in expected_pcs:
                assert stage == "front_control"
                continue
            assert slot in reference and wid == slot and validation["launch_edge"] <= tick < validation["idle_edge"]
            if stage in front_stages:
                milestones[stage,slot].append((pc,tick))
                continue
            if stage == "dispatch":
                milestones["dispatch",slot].append((pc,tick))
                continue
            assert stage in ("head", "collector", "fpu"), (mode, stage)
            key = stage, slot
            epoch = held.get(key)
            if epoch is None or epoch["pc"] != pc:
                if epoch is not None:
                    assert epoch["closed"], (mode, key, epoch)
                epoch = dict(pc=pc, last=tick-1, closed=False)
                held[key] = epoch
                entry = "fpu_valid" if stage == "fpu" else stage
                milestones[entry,slot].append((pc,tick))
                if stage == "head":
                    counts = dict(ineligible=0, eligible_wait=0, issued=0, eligible_seen=False,
                                  blocked=Counter(), fflags_release=[])
                    head_counts[slot].append(counts)
            assert not epoch["closed"] and epoch["last"]+1 == tick, (mode, key, epoch, tick)
            epoch["last"] = tick
            fire = int(e["fire"])
            assert fire in (0,1)
            if stage == "head":
                counts = head_counts[slot][-1]
                eligible, hazard, credit = (int(e[k]) for k in ("eligible", "hazard", "credit"))
                assert all(bit in (0,1) for bit in (eligible,hazard,credit))
                xmask, xheld, xafterwb = (int(e[k],0) for k in ("xmask", "xheld", "xafterwb"))
                conflict = xmask & xheld
                assert xmask & 1 and bool(conflict) == bool(int(e["xbusy"]))
                head_states[eligible,hazard,int(e["gafterwb"]),credit,xmask,conflict,xafterwb,fire] += 1
                if conflict & 1 and not xafterwb & 1:
                    assert int(e["wb_xwr"],0) & 1
                    counts["fflags_release"].append((tick,int(e["wbpc"],16)))
                if eligible and not counts["eligible_seen"]:
                    counts["eligible_seen"] = True
                    milestones["eligible",slot].append((pc,tick))
                if fire:
                    assert eligible
                    counts["issued"] += 1
                elif eligible:
                    counts["eligible_wait"] += 1
                else:
                    counts["ineligible"] += 1
                    if conflict & 1:
                        other = bool(hazard or credit or conflict & ~1)
                        state = "fflags_with_other" if other else "fflags_only"
                    elif conflict or hazard or credit:
                        state = "other_condition"
                    else:
                        state = "no_current_condition"
                    counts["blocked"][state] += 1
            elif stage == "collector":
                input_states[stage, str(int(e["collision"])), fire] += 1
            else:
                input_states[stage, "", fire] += 1
            if fire:
                epoch["closed"] = True
                name = {"head":"issue", "collector":"collector_fire", "fpu":"fpu_accept"}[stage]
                milestones[name,slot].append((pc,tick))
    assert line_count == validation["probe_lines"] and all(x["closed"] for x in held.values())
    return milestones, head_counts, head_states, input_states


def issue_intervals(mode, streams, head_counts, elements):
    """Partition each (previous issue, current issue] interval into disjoint cycle states."""
    totals = Counter()
    offsets = Counter()
    flags = Counter()
    serial = Counter()
    pairs = 0
    for slot, seq in streams.items():
        assert len(head_counts[slot]) == len(seq)
        for i, row in enumerate(seq):
            c = head_counts[slot][i]
            assert c["issued"] == 1 == c["eligible_seen"]
            assert row["issue"]-row["head"]+1 == c["ineligible"]+c["eligible_wait"]+1
            if i % (56*elements) == 0:
                continue
            gap = row["issue"]-seq[i-1]["issue"]
            before_head = row["head"]-seq[i-1]["issue"]-1
            assert before_head >= 0 and gap == before_head+c["ineligible"]+c["eligible_wait"]+1
            totals.update(dict(before_current_fma_head=before_head, head_registered_ineligible=c["ineligible"],
                               head_eligible_no_transfer=c["eligible_wait"], issue_transfer=1))
            flags.update(c["blocked"])
            last_retired = seq[i-1]["retire"]
            serial["previous_issue_to_previous_retire"] += last_retired-seq[i-1]["issue"]
            serial["previous_retire_to_next_issue"] += row["issue"]-last_retired
            offsets["previous_retire_to_first_eligible", row["eligible"]-last_retired] += 1
            offsets["previous_retire_to_issue", row["issue"]-last_retired] += 1
            for tick,wbpc in c["fflags_release"]:
                label = ("previous_retire_to_fflags_release_by_previous_fma_pc" if wbpc == seq[i-1]["pc"]
                         else "previous_retire_to_fflags_release_by_other_pc")
                offsets[label, tick-last_retired] += 1
            pairs += 1
    total = sum(totals.values())
    assert total == sum(serial.values())
    assert totals.pop("head_registered_ineligible") == sum(flags.values())
    for blocked in ("fflags_only","fflags_with_other","other_condition","no_current_condition"):
        totals["head_ineligible_"+blocked] = flags[blocked]
    partition = [dict(mapping=mode, state=k, adjacent_pairs=pairs, cycles=v, cycles_per_pair=round(v/pairs,6),
                      percent_of_same_slot_issue_intervals=round(100*v/total,6)) for k,v in totals.items()]
    timing = [dict(mapping=mode, interval=k, signed_offset_cycles=t, observations=n, adjacent_pairs=pairs)
              for (k,t),n in sorted(offsets.items())]
    chain = dict(mapping=mode, adjacent_pairs=pairs, issue_gap_cycles=total,
                 **serial, previous_issue_to_previous_retire_per_pair=round(serial["previous_issue_to_previous_retire"]/pairs,6),
                 previous_retire_to_next_issue_per_pair=round(serial["previous_retire_to_next_issue"]/pairs,6))
    return partition, timing, chain


def analyze_case(out, previous, insns, case):
    mode, warps, elements = case
    summary, slots = retirements(previous,insns,mode,warps,elements)
    check = verify_inputs(out,previous,mode,summary)
    front = ("schedule","fetchq","ic_req","decode","unlock")
    stages = (*front, "head","eligible","issue","collector","collector_fire","dispatch",
              "fpu_valid","fpu_accept","retire")
    events, counts, head_states, input_states = read_probe(out,mode,slots,check,front)
    streams = match_events(mode,slots,events,stages)
    cadence, latency = measure_times(mode,streams,stages,elements)
    rate = aggregate_rate(mode,streams,stages,elements)
    partition, timing, chain = issue_intervals(mode,streams,counts,elements)
    previous_loop = case_row(previous,"loop_activity.csv",mode)
    retired, = (r for r in cadence if r["stage"] == "retire" and r["adjacent_pair"] == "all")
    assert round(retired["mean_cycles"],3) == float(previous_loop["mean_same_slot_fma_gap_in_group"])
    assert rate[-1]["group_span_union_cycles"] == int(previous_loop["group_span_union_cycles"])
    issue, = (r for r in cadence if r["stage"] == "issue" and r["adjacent_pair"] == "all")
    assert issue["cycle_sum"] == sum(r["cycles"] for r in partition)
    signals = [dict(mapping=mode,registered_eligible=e,register_conflict=h,after_writeback_register_conflict=g,fu_goingfull=c,
                    xmask=x,current_xreg_conflict=xc,after_writeback_xreg_conflict=xa,issue_fire=f,
                    sampled_head_cycles=n)
               for (e,h,g,c,x,xc,xa,f),n in sorted(head_states.items())]
    downstream = [dict(mapping=mode, stage=k, collector_collision=col, input_fire=f, valid_slot_cycles=n,
                       cycles_per_warp_fma=round(n/28672,6))
                  for (k,col,f),n in sorted(input_states.items())]
    first_slot = streams[0]
    start = len(first_slot)//2 + 8*elements
    with (previous/"tile_service.csv").open(newline="") as stream:
        tile, = (r for r in csv.DictReader(stream) if r["mapping"] == mode and r["tile"] == "4")
    low = int(summary["launch_edge"])+int(tile["first_slot_load"])
    high = int(summary["launch_edge"])+int(tile["last_output_store"])
    sample = []
    for i,row in enumerate(first_slot[start:start+4]):
        assert low <= row["retire"] <= high
        sample.append(dict(mapping=mode,tile=4,slot=0,slot_fma_index=start+i,
                           pc=f"{row['pc']:08x}",**{k:row[k] for k in stages}))
    print(f"{mode}: {retired['samples']:,} adjacent pairs within batches; "
          f"{retired['mean_cycles']:.3f} cycles between same-slot retirements.")
    return dict(stage_cadence=cadence,stage_latency=latency,core_rate=rate,
                issue_intervals=partition,fflags_timing=timing,head_states=signals,
                downstream_valid=downstream,timeline_sample=sample,issue_after_retire=[chain])


def main(out, previous):
    insns = instructions(previous)
    tables = defaultdict(list)
    for case in CASES:
        for name, rows in analyze_case(out,previous,insns,case).items():
            tables[name].extend(rows)
    for name, rows in tables.items():
        write_rows(out/f"{name}.csv",rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", nargs="?", type=Path, default=HERE/"results")
    p.add_argument("--previous", type=Path, default=HERE.parent/"eight_heavy56_ilp/results")
    args = p.parse_args()
    main(args.out,args.previous)
