# Kernel timing, memory fences and L2 scans on RTL

| Measurement | Two-core ordinary fusion | Two-core split |
| --- | ---: | ---: |
| Complete device `run()` window | 10,859 | 203,388 |
| Core 0 / core 1 fence cycles | 0 / 0 | 133,207 / 34,120 |
| At least one core locked, at least one bank scanning | 0 | 162,731 |
| At least one core locked, no bank scanning | 0 | 4,582 |
| Neither condition | 10,859 | 36,075 |

Across the four tiles, each producer publication followed four distinct fence-lock intervals and each consumer acknowledgment followed two. The producer's intervals totaled 34,146, 30,270, 34,356 and 34,435 cycles by tile. On each of 15 producer intervals, bank 0 entered its scan state four times. On the shorter 4,458-cycle interval it entered twice. Only 14 cycles had both cores locked simultaneously. No cycle in the measured launch had a bank scanning while both cores' fence locks were clear. [Complete launch accounting](results/rtl_fence_windows.csv) · [Individual fence intervals](results/rtl_fence_intervals.csv)

From the project repository root in WSL, use the existing two-core DPI model and the four-tile application described in the [system setup](../SYSTEM.md). Both mappings execute the same archived device image, verified against [its SHA-256](../system-results/kernel.sha256). The observer compiles a copy of the Vortex simulator wrapper into a separate runtime directory and relinks the generated RTL objects. The script launches ordinary fusion and the explicitly placed 0→1 split in independent processes.

```bash
d=experiments/kmu_placement/rtl/gemm_trace
python3 "$d/rtl_fence_trace.py" "$d/results"
python3 "$d/rtl_fence_decode.py" "$d/results"
```

The decoder also works directly on the archived logs. It checks the full host result, placement, per-core TCU dispatches and stage counts against the earlier runs. It independently sums the cycles in which each scheduler advanced MCYCLE and requires them to match the corresponding host counter.

**Kernel window.** The common timebase is the RTL model's rising-edge index. `RUN_BEGIN` marks the next edge before `Processor::run()` asserts start. `RUN_END` marks the next edge when its wait-for-idle loop has completed. The decoder uses the difference of these edge indices for kernel duration and verifies that device busy is zero on return. This includes both cores' execution and device drain. DCR activity and cache maintenance outside `run()` are excluded. The host upload, readback and CPU calculation run outside this window.

**Signal intervals.** Each `FENCE` entry samples the LSU block's fence lock after an edge. Each `SCAN` entry records an L2 bank flush-state change. State 3 covers the bank's cache-line sweep. Reset-time bank initialization uses state 1. A state appearing at edge n is counted over [n, next change). `ACTIVE` records the actual MCYCLE increment on edge n for each core. The [summary](results/rtl_fence_windows.csv) counts simultaneous fence and scan activity once per global cycle. Four mutually exclusive occupancy categories partition the kernel interval. The [per-fence intervals](results/rtl_fence_intervals.csv) record each lock, the concurrently locked time on the other core, and the overlap with an active scan on any bank. Consecutive producer intervals are indexed by chronological order within the tile.

**Queue handoff.** The L2 observer samples the serialized read-modify-write at the bank, including address, operation, source port, old value and new value. The [per-tile results](results/rtl_fence_tiles.csv) identify the GEMM producer's ready publication and the consumer's first poll that observed that generation. Both tile-level files use tile indices 0–3 and queue sequence numbers 1–4. They also identify the consumer's ack publication and the producer's first successful ack poll when reusing a slot. The fourth and final tile leaves the last two acknowledgments for the host's end-of-kernel check.
