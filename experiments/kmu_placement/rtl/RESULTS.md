# RTL validation on Vortex v3.0

This experiment checks two properties of the GEMM–ReLU pipeline. A single core must finish a tile, release its output slot and reuse it correctly. With two cores, a request to put the producer and consumer on specific cores must reach those cores even under backpressure. The module test isolates routing. The system tests use the device binary and compare its output with a CPU reference.

## KMU routing

The RTL adds a one-launch placement register for a grid of two independent CTAs. The testbench connects the Verilated KMU and launch arbiter to two independently controlled ready/valid sinks. All 11 launches passed, with 23 accepted CTA requests. In the three targeted stalls the destination and payload stayed stable for 7, 9 and 5 clock edges while the opposite core remained ready. The tests also covered default routing, reuse of the default policy after a pinned launch, malformed pairs and a multi-CTA cluster. The upstream routing logic passed the default case and failed the test that required a CTA to wait for its designated core. [Unit test and reproduction](UNIT_TEST.md) · [Passing log](results/unit/test.log) · [Upstream negative control](results/unit/control_expected_failure.log)

## System workloads

| RTL model | Workload | Observable check |
| --- | --- | --- |
| Two cores, four warps per core, four lanes, L2 | Two single-thread CTAs report their own core IDs | Default, forward, reverse and default launches returned `0,1`, `0,1`, `1,0` and `1,0`. All four launches passed. [Device log](system-results/compact_rtlsim_probe.log) |
| One core, 16 hardware warps, DXA and WGMMA | Ordinary fusion with one tile, then the load/GEMM/ReLU pipeline with one and two tiles. K=16, output tiles of 64 × 32. | Each output equals the CPU reference. A one-slot queue must hand off the first tile, release the slot, accept the second tile and drain. SimX and RTL use the same device image. |
| Two cores, L2 and a placement register | Read the core ID in each CTA. Run separate producer and consumer CTAs on four tiles using a two-slot L2 queue. | Observe core IDs for both explicit assignments. Check intermediate slots, queue flags and all 8,192 final values against the reference. |

The [single-core report](../../persistent_pipeline/RESULTS.md#7-rtl-小规模检查) contains the per-case comparisons. The two-core [system driver](system.sh) and [verifier](verify_system.py) record the observed mapping and per-core counters. Cycles reported by the RTL scheduler count time when that core is busy. Each core can have a different count.

## Single-core results

The model used the TFR RTL tensor datapath, a DPI scalar FPU and four WGMMA compute warps. Three-stage execution added a load warp and a ReLU warp. Both drivers used the same device image and checked the activated FP32 output against the CPU reference element by element. [RTL build configuration](../../../archive/logs/persistent_pipeline/persistent_w16_rtl_20261127T095307Z/rtlsim_config.stamp) · [Per-launch hashes and counters](../../../results/persistent_pipeline/persistent_w16_rtl_results.json)

| Mapping | Output tiles | Values checked per backend | SimX cycles | RTL cycles |
| --- | ---: | ---: | ---: | ---: |
| Ordinary fusion | 1 | 2,048 | 3,512 | 3,761 |
| Three stages, one output slot | 1 | 2,048 | 13,060 | 13,171 |
| Three stages, one output slot | 2 | 4,096 | 23,546 | 23,585 |

The small one-tile run favored ordinary fusion on both backends. The two-tile run exercised handoff, reuse of the same output slot and final drain. These results apply to one persistent CTA at K=16.

## Two-core results

At M=64, N=128 and K=16, each run produced four tiles. Ordinary fusion assigned two tiles to each core. In the split mapping, the producer sent all four GEMM tiles through a two-slot L2 queue and the consumer applied ReLU. The host checked every output, the final raw GEMM tile in each reused slot and the ready/ack sequence of each slot. All four split launches had zero errors and the same output hash as ordinary fusion. [Verified split launches](system-results/system_rtlsim_dpi.csv) · [Ordinary fusion log](system-results/rtlsim_dpi_fused.log)

| Requested mapping | Actual GEMM / ReLU cores | TCU dispatches on cores 0 / 1 | Busy cycles on cores 0 / 1 |
| --- | --- | ---: | ---: |
| Ordinary fusion | Both / both | 256 / 256 | 10,831 / 10,855 |
| Pin producer to core 0 | 0 / 1 | 512 / 0 | 176,552 / 203,384 |
| Pin producer to core 1 | 1 / 0 | 0 / 512 | 207,793 / 180,961 |

The explicit assignments exchanged which core issued all 512 tensor operations. RTL also completed the default mapping before explicit assignment and an unpinned launch immediately after the reversed assignment. On this short stream the split mapping occupied both cores for substantially longer than ordinary fusion. Measuring an end-to-end speedup requires a common launch-to-completion counter. This test records each core's busy cycles.

A separate queue-only test used two slots for four rounds and checked reuse on both cores. From the first completed receive to the fourth, the consuming core recorded 48,100 RTL cycles for an empty payload and 48,825 for 37 words per round. SimX recorded 5,452 and 6,490 cycles. The large gap already appears without GEMM or a payload. The original 32-round RTL controls reached their 240-second host time limit before returning counters. [Queue control measurements and scope](results/queue_control/README.md)

The [per-round trace and fence measurements](queue_trace/README.md) align the core requests, L2 atomic updates and successful polls to the same four-round empty-payload run.

The [four-tile GEMM–ReLU trace](gemm_trace/README.md) measures device launch-to-completion time for ordinary fusion and split execution. It aligns tensor operations with queue handoffs, LSU fences and L2 scans while the two cores process the actual tile data.

The [long-stream RTL study](long_heavy56/README.md) follows both mappings from 8 to 128 output tiles at K=256 with 56 FP32 FMAs per element. It also replays the original SimX crossover binary on the two-core RTL model.

The two-core Verilator build uses the official DPI tensor dot product with RTL instruction issue, operand handling, KMU, DXA and memory system. Two attempts to elaborate the full two-core TFR datapath were stopped under memory pressure. The full TFR datapath passed the single-core tests above. The original four-launch RTL batch reached its aggregate wall-clock limit after completing the initial default split launch. The explicit forward run completed separately. The reverse and following default launch completed on the same open device. [Configuration, raw logs and reproduction](SYSTEM.md) · [Queue controls](results/queue_control/README.md)
