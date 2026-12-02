"""Validate four queue policies on RTL and measure the conditional cycle savings."""
import argparse
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from batched_ack.analyze import EVENTS, FOUR_TILE_HASH, decode, fields, write

POLICIES = ("ss", "sp", "ps", "pp")  # publisher first, acknowledger second


def verify_inputs(out, host_folder=None):
    images = {name: digest for digest, name in
              (line.split() for line in (out / "images.sha256").read_text().splitlines())}
    inputs = []
    for policy in POLICIES:
        info = {}
        with (out / f"rtl_{policy}.log").open() as stream:
            for line in stream:
                if not line.startswith("INPUT "):
                    break
                info.update(fields(line))
        folder = f"spatial_gemm_factor_{policy}"
        assert info["kernel_sha256"] == images[f"{folder}/kernel.vxbin"]
        assert info["host_sha256"] == images[f"{host_folder or folder}/spatial_gemm"]
        inputs.append(info)
    assert len({row["kernel_sha256"] for row in inputs}) == 4
    for key in ("host_sha256", "config_sha256", "observer_sha256"):
        assert len({row[key] for row in inputs}) == 1
    return dict(zip(POLICIES, inputs))


def effects(metric, cases):
    """Positive = fewer cycles/counts. Interaction = combined saving minus additive prediction."""
    ss, sp, ps, pp = (cases[p][metric] for p in POLICIES)
    pub_at_s, pub_at_p = ss - ps, sp - pp
    ack_at_s, ack_at_p = ss - sp, ps - pp
    combined = ss - pp
    predicted = pub_at_s + ack_at_s
    interaction = combined - predicted
    assert combined == pub_at_s + ack_at_p == ack_at_s + pub_at_p
    assert interaction == pub_at_p - pub_at_s == ack_at_p - ack_at_s
    return dict(metric=metric, ss=ss, sp=sp, ps=ps, pp=pp,
                publish_saving_if_single_ack=pub_at_s, publish_saving_if_paired_ack=pub_at_p,
                ack_saving_if_single_publish=ack_at_s, ack_saving_if_paired_publish=ack_at_p,
                mean_publish_saving=(pub_at_s+pub_at_p)/2, mean_ack_saving=(ack_at_s+ack_at_p)/2,
                additive_prediction_saving=predicted, predicted_pp_if_additive=ss-predicted,
                observed_combined_saving=combined,
                extra_saving_over_additivity=interaction)


def check_first_policy_change(out, cases, episodes):
    """Check the first observed difference in each one-factor comparison."""
    streams = {p: [line for line in (out / f"rtl_{p}.log").read_text().splitlines() if line.startswith(EVENTS)]
               for p in POLICIES}
    for a, b, core, operation in (("ss", "sp", 1, "release"), ("ps", "pp", 1, "release"),
                                  ("ss", "ps", 0, "publish"), ("sp", "pp", 0, "publish")):
        first = next(r for r in episodes if r["policy"] == a and r["core"] == core and r["operation"] == operation)
        edge = cases[a]["launch_edge"] + first["begin"]
        diff = next(i for i, (x, y) in enumerate(zip(streams[a], streams[b])) if x != y)
        assert streams[a][diff] == f"FENCE {edge} {core} 1", (a, b, streams[a][diff], streams[b][diff])
        assert cases[a]["launch_edge"] == cases[b]["launch_edge"]
        print(f"{a} vs {b}: {diff} common events before core {core}'s first skipped {operation} fence.")


def main(out, *, tile_count=4, output_hash=FOUR_TILE_HASH, host_folder=None):
    verify_inputs(out, host_folder)
    cases, handoffs, polls, episodes = {}, [], [], []
    for policy in POLICIES:
        s, t, w, e = decode(out / f"rtl_{policy}.log", policy, tile_count=tile_count, output_hash=output_hash,
                            paired_publish=policy[0] == "p", paired_ack=policy[1] == "p")
        batch = 2 if policy[0] == "p" else 1
        assert [x["producer_fences_started_at_ready"] for x in t] == [
            4*(i//batch + 1) for i in range(tile_count)]
        assert s["device_cycles"] == s["any_l2_scan_cycles"] + s["cycles_without_l2_scan"]
        cases[policy] = s
        handoffs.extend(t)
        polls.extend(w)
        episodes.extend(e)

    check_first_policy_change(out, cases, episodes)
    metrics = ("device_cycles", "any_l2_scan_cycles", "cycles_without_l2_scan",
               "producer_wait_counter", "producer_l2_poll_cycles", "consumer_wait_counter",
               "first_ready_publish", "first_ack", "final_ack_to_idle",
               "producer_fences", "consumer_fences", "producer_fence_cycles", "consumer_fence_cycles",
               "scan_only_producer_fence", "scan_only_consumer_fence", "scan_both_fences",
               "scan_only_cycles", *(f"bank{n}_scans" for n in range(4)))
    contrasts = [effects(k, cases) for k in metrics]
    duration, scan, no_scan = contrasts[:3]
    for key in duration.keys()-{"metric"}:
        assert duration[key] == scan[key] + no_scan[key]
    write(out / "summary.csv", list(cases.values()))
    write(out / "handoffs.csv", handoffs)
    write(out / "l2_ack_waits.csv", polls)
    write(out / "fence_intervals.csv", episodes)
    write(out / "factorial_effects.csv", contrasts)
    print("All four RTL runs passed the reference, placement, flag, fence, and image checks.")
    for p, s in cases.items():
        print(p, s["device_cycles"], s["any_l2_scan_cycles"], s["producer_wait_counter"])
    print("Combined cycle saving:", duration["observed_combined_saving"])
    print("Saving above additive prediction:", duration["extra_saving_over_additivity"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path, nargs="?", default=HERE / "results")
    main(p.parse_args().out.resolve())
