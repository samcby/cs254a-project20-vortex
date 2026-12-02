# Postprocessing intensity and the two-core crossover

Only the 56-FMA epilogue reaches end-to-end break-even on this grid, first at 96 tiles and at every measured size thereafter. At 48 FMAs the split kernel takes 4.62–6.51% more cycles than fusion across the 17 sizes. At 64 FMAs it takes 4.37–6.33% more. The experiment establishes no threshold beyond 128 tiles.

| FMA/element | Wins or ties | Stable threshold through 128 | Fusion cycles at 128 | Split cycles at 128 | Split cycle change |
|---:|---:|---:|---:|---:|---:|
| 48 | 0/17 | None observed | 2,381,581 | 2,491,499 | +4.62% |
| 56 | 9/17 | 96 | 2,555,415 | 2,531,015 | −0.95% |
| 64 | 0/17 | None observed | 2,729,356 | 2,848,592 | +4.37% |

At 128 tiles, the 48-FMA consumer spends 367,763 cycles polling for GEMM output, while the producer spends 26,527 polling for free slots. At 64 FMAs the producer polls for 353,230 cycles and the consumer for 45,693. At 56 FMAs those totals are 36,024 and 46,861 respectively. The shift in queue waiting is consistent with too little work on the consumer at 48 and backpressure from it at 64.

Across the central half of the 128-tile launch, the split kernel needs 768 more cycles per tile than fusion at 48 FMAs and 821 more at 64 FMAs. At 56 FMAs it saves 298 cycles per tile. The 48- and 64-FMA runs already trail by 109,221 and 118,569 cycles at the final output store. Extra drain contributes only 697 and 667 cycles respectively.

![End-to-end cycle difference at all measured stream lengths](crossover.png)

## Experimental design

Each independent device launch performs GEMM at K=256 with 64–128 output tiles in steps of four. We increase M by 64 rows per step and hold N=128 and the 64 × 32 tile shape fixed. Each mapping applies ReLU and the same number of dependent FP32 FMAs per element. Ordinary fusion assigns alternate tiles to the two cores. The cross-core launch uses core 0 for GEMM, eight warps on core 1 for postprocessing and two L2 queue slots for handoff.

The reported end-to-end cycle count includes kernel execution and the final cache flush. Input upload and CPU verification are outside the timed interval. A stable threshold is the smallest tested tile count that ties or wins against fusion and still does so at every larger tested size through 128.

The 48- and 64-FMA sweeps each have 136 fresh launches (17 sizes, two mappings, two seeds, stock and instrumented SimX). The 56-FMA reference comes from the preceding independent-launch sweep. Each FMA count uses the archived device checksum for that count and the same effective hardware configuration. Each launch checks all output values, final queue contents and flags, core placement, and work counts. The timing observer tracks the last store issued for each output tile. Queue waits measure the leader's time in the polling loop, including polling overhead and startup. Waits on opposite cores may overlap.

## Reproduction

From the repository root with the project Vortex environment installed:

```bash
exp=experiments/unified_evaluation/tile_stream/fma_sensitivity
TILE_STREAM_JOBS=10 bash "$exp/run.sh" "$exp"
python3 "$exp/compare_rounds.py" "$exp"
# Optional figure (matplotlib)
python3 "$exp/plot.py" "$exp"
```

[All paired cycles, steady-state rates and queue waits](measurements.csv) · [Thresholds](thresholds.csv) · [48-FMA logs](r48/) · [64-FMA logs](r64/) · [56-FMA reference](../dense/results/)
