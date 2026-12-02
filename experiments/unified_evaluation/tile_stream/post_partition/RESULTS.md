# Moving part of the 64-FMA epilogue to the GEMM core

## 128-tile pilot

Moving ReLU and four FMAs per element upstream was the fastest of the tested cuts. It recovers 138,296 cycles (4.85%) against the original cross-core implementation. It also saves 18,907 cycles (0.69%) against fusion in the same device image and 19,060 cycles against the archived fusion reference. Rerunning fusion in each image matters because its measured cycles vary by up to 275.

| Upstream work after GEMM | Downstream work | Cross-core cycles | Paired fusion | Middle cycles/tile, cross-core | Producer poll | Consumer poll |
|---|---|---:|---:|---:|---:|---:|
| None | ReLU + 64 FMAs | 2,848,592 | 2,729,356 | 22,019 | 353,230 | 45,693 |
| ReLU only | 64 FMAs | 2,896,417 | 2,729,081 | 22,411 | 364,748 | 46,776 |
| ReLU + 4 FMAs | 60 FMAs | 2,710,296 | 2,729,203 | 20,936 | 26,664 | 67,357 |
| ReLU + 8 FMAs | 56 FMAs | 2,888,234 | 2,729,203 | 22,326 | 26,664 | 389,163 |
| ReLU + 16 FMAs | 48 FMAs | 3,221,173 | 2,729,203 | 24,949 | 26,664 | 1,062,755 |

At 4+60 the producer spends far less time polling for reusable slots and the mid-run interval falls by about 1,083 cycles/tile. Moving another four rounds upstream leaves the producer poll count unchanged while the consumer's time polling for GEMM output grows sharply. The queue counters locate the change in stage balance. They do not uniquely explain instruction-level or memory-system costs in each binary.

## Independent launches at 64 through 128 tiles

The 4+60 variant beats the original split at all 17 sizes. Against fusion in the same binary, it first wins at 100 tiles and remains ahead at all eight tested sizes from 100 to 128 by 0.13–0.82%. At 96 tiles its 2,041,883 cycles sit between the paired fusion's 2,041,789 and the archived fusion's 2,041,966. The sign at 96 depends on the control (94 cycles slower or 83 cycles faster). At 92 it still trails paired fusion by 6,036 cycles; at 100 it wins by 7,049. The 100-tile threshold holds against both baselines within the measured range.

All 176 launches passed (40 pilot and 136 sweep launches including the 128-tile repeat). The 128-tile pilot and dense result match. Results concern the measured shapes and this synthetic epilogue in timing SimX.

[All 17 independent comparisons](results/dense.csv) · [Pilot and threshold figure](results/partition.png)

## Method

K=256, N=128, FP16 inputs and FP32 accumulation and output. All pilot launches produce 128 complete 64 × 32 output tiles. The fusion baseline uses two cores to compute alternate tiles. The split kernel uses four compute warps on core 0 and eight postprocessing warps on core 1, with the same two 8-KiB L2 queue slots as the preceding experiment.

The original split kernel sends the raw GEMM accumulator. The variants apply ReLU in the producer's accumulator registers and perform 0, 4, 8, or 16 dependent FP32 FMAs before waiting for a free slot. The consumer performs the remaining FMAs, for a total of 64 in the original order for every output. Both original ready/ack handshakes remain in place. The p0 control moves ReLU alone. Each variant also reruns the ordinary fused kernel from its own device image, since recompilation can change layout and timing.

Each fresh launch checks the final output against the full CPU recurrence, both final queue slots against the appropriate CPU prefix, the queue sequence numbers and the physical core assignments. For every shape and seed the analysis checks the output hash against the archived 64-FMA results. Stock and observed SimX must agree on cycles and counters. The two input seeds must produce identical timing and different output hashes. Effective configurations are compared to the reference.

End-to-end cycles include cache flush. Middle cycles/tile use ordered last-output-store times across the central half of each launch. The recorded waits are leader polling times, can overlap work on the opposite core, and cannot be added to derive elapsed time. For the pilot, the fastest split variant that beats both its paired fused baseline and the original fused baseline qualifies for an independent 64–128-tile sweep at increments of four. The selection uses only the 128-tile pilot.

## Reproduction

From the repository root in the existing Vortex WSL/Linux environment:

```bash
d=experiments/unified_evaluation
out="$d/tile_stream/post_partition/results"
TILE_STREAM_SERIES=partition TILE_STREAM_JOBS=10 bash "$d/run.sh" tile_stream "$out"
python3 "$d/tile_stream/post_partition/compare.py" "$out"
```

[Pilot comparisons](results/pilot.csv) · [Per-run records, checksums and traces](results/)

