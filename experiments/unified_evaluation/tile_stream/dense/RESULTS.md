# Independent launch break-even for the 56-FMA epilogue

The cross-core pipeline first wins at **96 output tiles**. It wins at all nine supported sizes from 96 through 128. Ordinary fusion wins at all eight sizes from 64 through 92. The smallest winning margin is 5,155 cycles at 100 tiles. The margin varies with shape.

| Output tiles | Ordinary fusion, cycles | Cross-core, cycles | Cross-core minus fusion |
|---:|---:|---:|---:|
| 64 | 1,270,000 | 1,279,183 | +9,183 |
| 80 | 1,589,084 | 1,591,600 | +2,516 |
| 84 | 1,671,947 | 1,673,972 | +2,025 |
| 88 | 1,744,970 | 1,746,920 | +1,950 |
| 92 | 1,825,839 | 1,829,582 | +3,743 |
| 96 | 1,911,586 | 1,905,265 | −6,321 |
| 100 | 1,992,129 | 1,986,974 | −5,155 |
| 128 | 2,555,415 | 2,531,015 | −24,400 |

![Time difference across all seventeen launch sizes](results/break_even.png)

## Why the earlier trace crossed at output 84

In the 128-tile launch, the cross-core kernel issued its 84th tile's final Y store 373 cycles before fusion issued its corresponding store. Both kernels continued processing additional tiles. In a launch with exactly 84 tiles, that boundary arrives at cycle 1,666,672 for fusion and 1,667,983 for the pipeline. The pipeline is already 1,311 cycles behind at this point. The remaining work through cache flush takes 5,275 and 5,989 cycles respectively, adding another 714 cycles to the pipeline's deficit. At 96 tiles its last output is 7,035 cycles ahead and its tail costs 714 extra cycles, preserving a 6,321-cycle win. These measured boundaries account for the gaps without assuming a constant cost per tile.

## Experimental controls and validation

Each size starts in a fresh SimX process and issues its own device launch. Timing includes kernel execution, drain and cache flush. Host transfers, initialization and CPU verification are outside the measured interval. K stays at 256, N at 128, and the tile shape at 64 × 32. As M grows from 1,024 to 2,048 in steps of 64, the output gains exactly four complete tiles per step. Both kernels apply ReLU and 56 FP32 FMAs per element. The split launch assigns eight warps on core 1 to the epilogue and uses two L2 queue slots. Fusion splits tiles evenly across the same two cores. B stays fixed per seed and larger inputs retain the smaller A as a prefix.

The 17 sizes × 2 mappings × 2 input seeds × 2 simulator variants give 136 independent launches. Validation checks every final output against the CPU reference, plus queue flags, final slots, core placement, and DXA and TCU work counts. Stock and observed SimX must agree on launch cycles and counters, and both seeds must yield identical timing with distinct output hashes. The 64- and 128-tile endpoints are compared against the prior sweep. The effective configuration and device-image checksum are checked at build time.

## Reproduction

From the repository root in the project Vortex environment:

```bash
d=experiments/unified_evaluation
out="$d/tile_stream/dense/results"
TILE_STREAM_SERIES=dense TILE_STREAM_JOBS=8 bash "$d/run.sh" tile_stream "$out"
# Recompute the comparison from saved logs without simulating again.
python3 "$d/tile_stream/analyze.py" "$out" {64..128..4}
python3 "$d/tile_stream/dense/compare.py" "$out"
# Optional plot (matplotlib).
python3 "$d/tile_stream/dense/plot.py" "$out"
```

[All 17 independent comparisons](results/comparison.csv) · [Per-seed measurements](results/summary.csv) · [Tile timestamps](results/tile_completions.csv) · [Raw logs and configuration](results/)
