# Counting tensor computation on the two-core RTL model

Both runs load the existing `spatial_gemm` device binary at M=64, N=128, K=16 and seed 1. The split run pins the producer to core 0 and the consumer to core 1. The ordinary fusion control uses the default placement. The Verilator model uses its DPI dot product and the RTL issue, operand and memory paths. The added observer only reads generated model fields.

## Measurement

Each of the four TCU blocks on each core has a five-bit `VX_tcu_core.fedp_delay_pipe`. The high bit captures an accepted compute micro-operation (`fedp_enqueue`) at the rising edge. Its value advances one stage per clock. The observer records all five bits after that edge, at global cycle `timestamp/2 - 1`. Counting cycles with any bit set measures cycles with a valid dot product in flight. It excludes setup operations and gaps between micro-operations. This signal does not measure electrical activity or the cycles that overlap would save under a different schedule.

A 64 × 32 output tile uses four compute warps. With NRC=16, the dense WGMMA has 16 combinations of M and N substeps and two K substeps per warp. At K=16 the program makes one call per warp per output tile. This gives 32 accepted dot-product micro-operations per block and 128 per tile. Each block receives its warp's tile stream in program order. The decoder reconstructs every pipeline stage for every recorded cycle from the acceptance times. It checks those bits against the trace and checks the number of accepted micro-operations against the host's independent per-core TCU dispatch counters. Each tile accounts for 640 valid stage slots; simultaneous slots contribute just one tick to the tile's wall-clock activity.

Each trace also records changes to the two cores' LSU fence locks, the four L2 flush state machines (`STATE_FLUSH`) and L2 atomic serialization points. The corresponding bits use the same edge numbering as the dot-product sampler. Time windows are half open. Tile numbers are zero based.

- [Activity by cycle and tile](results/rtl_tcu_activity.csv) records accepted micro-operation count, valid stage count, active block mask, fence mask and scan mask.
- [Per-tile totals](results/rtl_tcu_tiles.csv) includes the first and last acceptance, last valid cycle, distinct issue and valid cycles, and the intersections with fence and L2 scan activity.
- [Next-tile overlap](results/rtl_tcu_overlap.csv) counts producer tile `j+1` activity inside consumer tile `j` intervals. The boundaries in this file are L2 serialization edges. They can be distinguished from core instruction completion timestamps in the combined analysis.

## Results at K=16

Both runs pass the numerical checks and accept 512 arithmetic micro-operations. In the split mapping, the four producer tiles have 65, 199, 202 and 199 cycles with a valid dot product in flight. Only tile 1 intersects a consumer fence or an L2 scan. All 199 of its active cycles overlap both signals.

From each consumer's first successful ready poll through its acknowledgement, the producer has 401, 199, 0 and 0 arithmetic-active cycles, respectively. During the first window it computes tiles 1 and 2, and during the second it computes tile 3. The kernel can compute a tile before it waits to reuse that tile's output slot. Together these four consumer windows span 161,903 cycles, of which 600 (0.37%) contain producer dot-product activity. The fused control has 406 active wall-clock cycles over both cores, counted once when both are active. None coincides with a fence or scan. These measurements cover the tensor unit; they leave other activity, including data movement, outside the numerator.

## Reproduce

From this directory in the prepared Vortex v3 WSL environment, run the two commands below. The first verifies the kernel hash, links a separate model with the sampler and runs ordinary fusion and split concurrently as independent processes. The second can also regenerate the CSVs directly from the archived raw logs. Pass an output directory as the last argument of both commands to save a new run elsewhere.

```bash
python3 rtl_tcu_trace.py
python3 rtl_tcu_decode.py
```
