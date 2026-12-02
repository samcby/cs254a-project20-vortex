# Matched two-core mappings with a 64-FMA epilogue

At 100 and 128 output tiles, the cross-core 4+60 kernel has the lowest device latency among the four tested implementations. At 96 tiles, fusion and cross-core finish within 161 cycles of each other. Their order at that size changed from the previous device image.

| Output tiles | Ordinary fusion | Cross-core 4+60 | Intra-core, 1 post warp/core | Intra-core, 2 post warps/core |
|---:|---:|---:|---:|---:|
| 96 | 2,041,827 | 2,041,666 | 4,540,524 | 2,529,413 |
| 100 | 2,130,353 | 2,123,650 | 4,742,320 | 2,634,787 |
| 128 | 2,729,179 | 2,710,372 | 6,050,810 | 3,366,774 |

Moving from one to two intra-core postprocessing warps reduces launch latency by 44.36% at 128 tiles. The two-warp configuration still uses 23.36% more cycles than ordinary fusion. Cross-core saves 18,807 cycles (0.69%) against fusion at this size. The preceding same-work image gave 18,907 cycles of savings. At 96 tiles the previous image put cross-core 94 cycles behind fusion, whereas the present image puts it 161 ahead (0.008%). The three measured sizes support treating 96 as a near tie and agree with the previous sweep's wins at 100 and 128.

## Where the time goes

| At 128 tiles | Cycles to first output | Middle cycles/output tile | Last output to finish | Off-chip block KiB |
|---|---:|---:|---:|---:|
| Ordinary fusion | 45,934 | 21,198 | 4,980 | 3,280.25 |
| Cross-core 4+60 | 47,410 | 20,936 | 5,959 | 3,375.50 |
| Intra-core, 1 post warp/core | 111,984 | 47,330 | 4,513 | 3,238.50 |
| Intra-core, 2 post warps/core | 73,438 | 25,590 | 4,614 | 3,240.69 |

Both intra-core configurations issue less off-chip block traffic than ordinary fusion. Their main timing deficit is visible throughout the middle of the launch. With one shared-memory output slot per CTA, GEMM must wait for the previous tile's consumers to release the slot before writing its next tile.

| At 128 tiles, cycles per core | Intra-core, 1 post warp | Intra-core, 2 post warps |
|---|---:|---:|
| GEMM blocked waiting to reuse slot, core 0 | 4,895,840 | 2,264,801 |
| GEMM blocked waiting to reuse slot, core 1 | 5,032,589 | 2,396,216 |
| Consumers waiting for ready, core 0 / core 1 | 39,064 / 39,091 | 39,115 / 39,188 |
| Final GEMM wait for slot release, either core | 85,902 | 43,440 |

These intervals begin when every warp of the waiting role has reached the corresponding barrier. Slot reuse excludes the last handoff. The final wait starts when all GEMM warps arrive at the last free barrier and can start long before the last output store. Waits on different cores can overlap. The evidence points to throughput of the local postprocessing stage, including reads, arithmetic, writes and synchronization, as a constraint in both intra-core configurations.

![Slot service and GEMM wait for three consecutive local tiles on core 0](results/handoff_128.png)

## Workload, controls and checks

K=256, N=128, M=16 times the output tile count. The device computes GEMM with FP16 inputs and FP32 accumulation and then applies ReLU followed by 64 dependent FP32 FMAs per output element. There are two cores with eight hardware warp contexts each, 32 lanes/warp, enabled DXA/TCU, shared 1 MiB L2 and private D-cache disabled. All four kernels are compiled into the same device image.

Ordinary fusion computes and postprocesses alternate tiles on both cores in registers. Intra-core also splits alternate tiles across both cores, with one loader, four GEMM warps, one or two postprocessing warps per core, double-buffered inputs and a single 8 KiB shared output slot. The postprocessing warps share disjoint elements and apply the entire epilogue. Cross-core uses the previous 4+60 split, with GEMM, ReLU and four FMAs on core 0, followed by 60 FMAs on core 1's eight consumer warps via two L2 slots. These are complete mapping comparisons. Role allocation, location of handoff and intermediate storage differ.

Every reported cycle count comes from an independent launch through final cache flush, excluding host preparation and checking. Tile completion is timed at the last of its 2,048 distinct final-output stores leaving the LSU. The steady rate uses the difference between the 75% and 25% output completion ranks divided by half the tile count. All 48 runs (3 shapes × 4 modes × 2 seeds × stock/observed SimX) passed the full CPU reference. Output hashes match the preceding 4+60 sweep. Cycle counts, work counters and outputs agree with and without observers. Both input seeds reproduce the timing. Trace checks cover core assignments, DXA and TCU work, output counts, and each local output barrier. These results apply to the tested synthetic epilogue and warp allocations in timing SimX.

## Reproduction

From the repository root in the project Vortex environment:

```bash
d=experiments/unified_evaluation
exp="$d/tile_stream/mapping_compare"
TILE_STREAM_JOBS=10 bash "$d/run.sh" mapping_compare "$exp/results"
# Inspect saved runs or regenerate the optional figure.
python3 "$exp/analyze.py" "$exp/results"
python3 "$exp/waits.py" "$exp/results"
python3 "$exp/plot.py" "$exp/results"
```

[All paired measurements](results/comparison.csv) · [Slot waits by core](results/wait_summary.csv) · [Slot waits by tile](results/slot_waits.csv) · [Individual logs, effective configuration and image checksum](results/)

