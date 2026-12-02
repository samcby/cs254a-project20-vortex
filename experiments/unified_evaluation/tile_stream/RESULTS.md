# Effect of stream length on two-core GEMM and postprocessing

At 128 output tiles the cross-core pipeline saves 24,400 SimX cycles (0.95%) over two-core ordinary fusion. At 64 tiles fusion still leads by 9,183 cycles. The pipeline already produces outputs faster in the middle of the 16-tile run.

| Output tiles | Fused cycles | Split cycles | Split cycle change | Fused steady cycles/tile | Split steady cycles/tile |
|---:|---:|---:|---:|---:|---:|
| 16 | 321,201 | 339,286 | +5.63% | 19,718.6 | 19,492.4 |
| 32 | 639,102 | 652,198 | +2.05% | 19,764.6 | 19,526.8 |
| 64 | 1,270,000 | 1,279,183 | +0.72% | 19,744.6 | 19,569.7 |
| 128 | 2,555,415 | 2,531,015 | −0.95% | 19,839.8 | 19,541.7 |

## Measurement

Only the number of rows M changes (256, 512, 1024, 2048). N=128, K=256 and each tile has 64 × 32 outputs. With each seed, B is identical across sizes and the first M rows of A are shared. The runs reuse the previous 56-round device binary and hardware configuration. Both kernels apply ReLU and 56 dependent FP32 FMAs to each output element. Ordinary fusion assigns alternate tiles to two cores with four compute warps per core. The split kernel pins GEMM to core 0 and eight postprocessing warps to core 1, with two slots in the shared L2 queue.

End-to-end cycles cover the device launch through cache flush, excluding host preparation, upload and verification. For each tile the observer timestamps the final distinct 4-byte Y store request leaving its core's LSU. This boundary precedes cache writeback. For ordered output times C₁ through Cₙ, steady cycles per tile are (C₃ₙ/₄ − Cₙ/₄)/(n/2). Both boundaries end on a pair, which accommodates fusion finishing two tiles close together. The central 75% window gives the same ranking at all four sizes.

## Where the 128-tile gain comes from

| Interval | Fused cycles | Split cycles | Split minus fused |
|---|---:|---:|---:|
| Launch to second output | 43,854 | 63,117 | +19,263 |
| Second through last output | 2,506,461 | 2,461,966 | −44,495 |
| Last output through launch completion | 5,100 | 5,932 | +832 |
| Whole launch | 2,555,415 | 2,531,015 | −24,400 |

Time to the first output differs by only 490 cycles. Fusion finishes its second output 632 cycles after its first. The split kernel takes another 19,405 cycles to finish its second output. Across all four sizes the initial two-output gap is identical. At 128 tiles the split pipeline recovers that gap over the remaining 126 outputs. Its cleanup still takes longer. In the 128-tile trace the split kernel is 252 cycles behind at output 82, then 373 cycles ahead at output 84 and ahead at every subsequent even count. This comparison follows one long launch. Launches with exactly 82 or 84 tiles were not measured. M also changes the memory footprint. The measured rates can vary with size, so the data do not establish a universal break-even count.

![Cumulative completion gap, positive values indicate fusion is ahead](results/completion_gap.png)

## Validation and reproduction

Run from the repository root in the same Vortex v3 environment as the unified evaluation. The first command builds the kernels, compares the binary hash and effective configuration to the prior sweep, runs both simulators and performs the checks.

```bash
d=experiments/unified_evaluation
bash "$d/run.sh" tile_stream "$d/tile_stream/results"
python3 "$d/tile_stream/analyze.py" "$d/tile_stream/results"
# Optional figure, requires matplotlib.
python3 "$d/tile_stream/plot.py" "$d/tile_stream/results"
```

The 32 launches span four sizes, two mappings, seeds 1 and 2026, and stock and observed SimX. Each passes the host's elementwise reference and final queue checks. Each stock/trace pair matches on cycles, counters, wait times and output hash. The seeds produce different outputs but identical completion timelines. The 16-tile results match the archived stage-balance runs. Some long runs print a ten-second host watchdog notice and subsequently complete successfully.

[Per-run counters and timing windows](results/summary.csv) · [Per-tile completions](results/tile_completions.csv) · [Raw logs, binary checksum, and effective configuration](results/)

