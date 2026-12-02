"""Validate the sweep and measure sustained throughput from ordered tile completions."""
import csv
import itertools
import os
import re
import sys
from pathlib import Path

out = Path(sys.argv[1])
rounds = int(os.environ.get("TILE_STREAM_ROUNDS", "56"))
sizes = tuple(map(int, sys.argv[2:])) or (16, 32, 64, 128)
archive = Path(__file__).resolve().parents[1] / "stage_balance/wide"
summaries, completions = [], []
signatures, seeds = {}, {}
def counters(lines, tag):
    [line] = [line for line in lines if line.startswith(tag + " ")]
    return dict(field.split("=") for field in line.split()[1:])

def save(name, rows):
    with (out / name).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)

for n, mode, seed in itertools.product(sizes, ("fused", "split8"), (1, 2026)):
    name = f"n{n}_s{seed}_{mode}"
    stock, trace = [(out / f"{name}_{profile}.log").read_text().splitlines()
                    for profile in ("stock", "trace")]
    for lines in (stock, trace):
        assert "PASSED!" in lines, name
    if n == 16:
        prior = (archive / f"r{rounds}_k256_s{seed}_{mode}.log").read_text().splitlines()
    for tag in ("STAGE", "BALANCE", "VERIFY"):
        assert counters(stock, tag) == counters(trace, tag), (name, tag)
        if n == 16:
            assert counters(stock, tag) == counters(prior, tag), (name, tag, "prior")
    stage = counters(stock, "STAGE")
    verify = counters(stock, "VERIFY")
    balance = counters(stock, "BALANCE")
    assert verify["mode"] == stage["name"] == mode
    assert int(verify["K"]) == 256 and int(verify["seed"]) == seed and int(balance["rounds"]) == rounds
    assert all(int(v) == 0 for k, v in verify.items() if k.endswith("errors"))
    assert (verify["core0"], verify["core1"]) == ("0", "1")
    assert int(verify["tiles0"]) == int(verify["tiles1"]) == (n if mode == "split8" else n // 2)
    assert verify["hash"] == signatures.setdefault((n, seed), verify["hash"])
    assert int(stage["transfers"]) == n * 32
    tcu = [int(stage[k]) for k in ("tcu0", "tcu1")]
    assert tcu == ([n*2048, 0] if mode == "split8" else [n*1024]*2)
    end = int(stage["cycles"])
    events = [tuple(map(int, line.split()[1:])) for line in trace if line.startswith("OUT ")]
    assert len(events) == n and sorted(tile for _, _, tile in events) == list(range(n)), name
    assert all(core == (1 if mode == "split8" else tile % 2) for _, core, tile in events)
    times = [cycle for cycle, _, _ in events]
    assert times == sorted(times) and 0 < times[0] <= times[-1] < end
    boundaries = [m.groups() for line in trace if (m := re.fullmatch(r"FLUSH_(START|END) (\d+)", line))]
    assert boundaries and len(boundaries) % 2 == 0 and int(boundaries[-1][1]) == end
    flush = 0
    last = times[-1]
    for begin, finish in zip(boundaries[::2], boundaries[1::2]):
        assert (begin[0], finish[0]) == ("START", "END") and last <= int(begin[1]) <= int(finish[1])
        last = int(finish[1])
        flush += last - int(begin[1])
    for rank, (cycle, core, tile) in enumerate(events, 1):
        completions.append(dict(tiles=n, mode=mode, seed=seed, rank=rank, tile=tile, core=core, cycle=cycle))
    def rate(first, final):
        return (times[final-1] - times[first-1]) / (final-first)
    row = dict(tiles=n, mode=mode, cycles=end, mean=end/n, middle50=rate(n//4, 3*n//4),
               middle75=rate(n//8, 7*n//8), first_output=times[0], second_output=times[1],
               after_pair_rate=rate(2, n), last_output=times[-1], tail=end-times[-1], flush=flush,
               producer_wait=int(balance["producer_wait"]), consumer_wait=int(balance["consumer_wait"]),
               dram_reads=int(stage["reads"]), dram_writes=int(stage["writes"]))
    assert (row, events) == seeds.setdefault((n, mode), (row, events))
    summaries.append(dict(seed=seed, output_hash=verify["hash"], **row))

assert all(signatures[n,1] != signatures[n,2026] for n in sizes)
save("summary.csv", summaries)
save("tile_completions.csv", completions)
for n in sizes:
    fused, split = [seeds[n,m][0] for m in ("fused", "split8")]
    print(n, fused, split, flush=True)

