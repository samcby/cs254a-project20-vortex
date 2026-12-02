# SimX measurement for four-tile GEMM–ReLU

The existing two-core timing model and device image ran with M=64, N=128, K=16 and seed 1. Split assigns producer CTA 0 to core 0 and consumer CTA 1 to core 1. Ordinary fusion uses the default placement and divides four 64×32 tiles across the two cores. Each mode ran in a fresh process with the original library and again with the observer. The entire host output matched within each pair, including its counters and the CPU reference checks. Both modes produced hash `8943531074603557669` and zero output, queue-payload and flag errors. [Split host result](results/simx_split_observed.log) · [Fused host result](results/simx_fused_observed.log)

| Mode | SimX kernel cycles | Host MCYCLE delta | Either LSU fence held | L2 bank scan cycles in kernel | Distinct WGMMA issue cycles (both cores combined) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ordinary fusion | 10,448 | 10,793 | 0 | 0 | 249 |
| Split | 34,934 | 35,381 | 24 | 0 | 205 |

The kernel window starts immediately after the host-triggered KMU start, before the first simulator tick. It ends when all clusters and pending simulation channels have drained, as defined by `ProcessorImpl::run()`. The host harness reads MCYCLE around the launch and includes later simulator ticks. L2 processing after the kernel is visible in both traces. In the split run the producer held its LSU block's fence lock for 16 cycles and the consumer for 8, without any simultaneous locks. [Window counters](results/simx_summary.csv) · [Individual fence intervals](results/simx_fences.csv)

A WGMMA event marks the operand-ready execution of a compute micro-operation inside `TcuUnit::Impl::tick`. Setup operations and retries after computation are excluded. Within each warp the same 32 distinct step tuples repeated once per tile. Four compute warps therefore generated 128 accepted operations per tile. All 512 operations in each run matched the hardware-counter total. Multiple blocks can accept work on one tick, so the count of distinct issue cycles uses their union. [Tile windows](results/simx_tiles.csv)

The split consumer handles a tile between its first matching ready poll and its ack. Using the two L2 atomic serialization edges for this interval, all 128 operations for GEMM tile 1 and all 128 for tile 2 occurred during consumption of tile 0. All 128 for tile 3 occurred during consumption of tile 1. Tile indices are zero-based. The distinct issue-cycle counts were respectively 43, 32 and 98. These counts also hold when the interval begins at the consumer LSU return and ends at its ack request. The interval includes queue reads, activation, output stores and synchronization. No compute event landed on a SimX fence-lock or L2 scan cycle. [Handoff timestamps](results/simx_handoff.csv) · [Pairwise overlap](results/simx_overlap.csv)

Run the commands from this directory after building the existing SimX system and application as described in the [system setup](../SYSTEM.md). The script checks the pinned Vortex revision and the archived device hash. It relinks the observer in a separate Linux directory. Only the second command is needed to recompute the tables from archived events.

```bash
python3 simx_gemm.py results
python3 simx_decode.py results
```
