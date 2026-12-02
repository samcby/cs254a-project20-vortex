"""Audit the L2 trace and summarize the four queue generations."""

import csv
from pathlib import Path
import sys


def decode(source):
    lines = source.read_text().splitlines()
    warp, = [line for line in lines if line.startswith("WARP ")]
    summary = {k: int(v) for k, v in (word.split("=") for word in warp.split()[1:])}
    assert (summary["p_core"], summary["c_core"], summary["depth"], summary["words"]) == (0, 1, 2, 0)
    assert summary["p_done"] == summary["c_done"] == 4
    assert all(summary[k] == 0 for k in ("timeouts", "prime_errors", "word_errors", "digest_errors",
                                        "coverage_errors", "flag_errors"))

    events = [{k: int(v, 0) for k, v in (word.split("=") for word in line.split()[1:])}
              for line in lines if line.startswith("L2_AMO ")]
    # In this kernel the first SWAP is the consumer's start signal; all other
    # flag addresses follow from Shared's 128-byte-aligned Flag[4] members.
    first = next(event for event in events if event["op"] == 3)
    base = first["addr"]
    flags = {base: "start", base + 128: "ready0", base + 256: "ready1",
             base + 640: "ack0", base + 768: "ack1"}
    values = dict.fromkeys(flags.values(), 0)
    publications = {}
    polls = {}
    assert first["rhs"] == 1 and base % 128 == 0
    for event in events:
        flag = flags[event["addr"]]
        assert event["old"] == values[flag]
        if event["op"] == 3:
            assert event["new"] == event["rhs"] and event["new"] > event["old"]
            values[flag] = event["new"]
            publications[flag, event["new"]] = event["cycle"]
        else:
            assert event["op"] == 2 and event["rhs"] == 0 and event["new"] == event["old"]
            polls.setdefault((flag, event["old"]), []).append(event["cycle"])
    assert values == {"start": 1, "ready0": 3, "ready1": 4, "ack0": 3, "ack1": 4}
    assert len(publications) == 9

    def matching(flag, generation):
        return next(c for c in polls[flag, generation] if c > publications[flag, generation])

    for sequence in range(1, 5):
        slot = (sequence - 1) % 2
        ready, ack = f"ready{slot}", f"ack{slot}"
        ready_cycle = publications[ready, sequence]
        poll_cycle = matching(ready, sequence)
        ack_cycle = publications[ack, sequence]
        assert ready_cycle < poll_cycle < ack_cycle
        # The producer polls ACK only for reuse. For generations 3 and 4
        # polling the same slot may have observed an older ACK while spinning.
        ack_poll = matching(ack, sequence) if sequence <= 2 else None
        if sequence > 2:
            assert (ack, sequence) not in polls
        yield dict(sequence=sequence, slot=slot, ready_swap=ready_cycle, consumer_add_match=poll_cycle,
                   ack_swap=ack_cycle, producer_add_match=ack_poll)


if __name__ == "__main__":
    rows = list(decode(Path(sys.argv[1])))
    writer = csv.DictWriter(sys.stdout, fieldnames=rows[0].keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
