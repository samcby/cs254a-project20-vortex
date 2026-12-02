# Core and L2 edge trace

The observer runs the archived four-round, zero-word queue with both cores and L2 in the same Verilator process. It hashes the original host executable and device image, relinks a private copy of the simulator wrapper against the original DPI model objects, and reads generated signals on each simulated clock. The host returned zero errors, four acknowledgments and the original 48,100-cycle consumer interval. [Host log](results/rtl_core_host.log) · [Compressed raw trace](results/rtl_core.log.gz)

## Events

- **LSU acceptance** is the valid/ready handshake of the LSU execute interface in `VX_lsu_slice` on the rising edge. The trace records the instruction PC, lane-zero byte address and request data. The six atomic PCs come from the four-round image disassembly.
- **L2 update** is the edge capturing a valid atomic operation in the L2 bank commit pipeline. Each logged event includes the byte address, old value, operand and result.
- **Core completion** is the final packet transfer at the core commit arbiter. Its output is always ready. The operand collector interface has the same packed payload as the writeback bus. The sampler uses the arbiter's per-slot `committed_warps` bit to include instructions that discard their result in x0. A successful poll requires both an active lane zero and the expected generation in the returned lane-zero register value.
- The wrapper samples core handshakes immediately before each rising edge, after the low-phase evaluation. The L2 sampler reads the registered update after the same edge. Both record the zero-based ordinal of that edge. For each core, address and opcode the decoder matches issuing instructions, L2 events and completion records in order, and checks the data. It matched all 25 atomics, including the startup handshake and unsuccessful polls. [Per-instruction matches](results/rtl_core_amos.csv) · [Per-round times](results/rtl_core_rounds.csv)

## Consumer timing window

The consumer's stored starting counter came from the low-word CSR read at `0x80000640`. The ending counter came from `0x80000664`. The commits occurred at global edges 29,990 and 78,090 and returned 29,927 and 78,027. Both differences are 48,100. [CSR samples](results/rtl_core_mcycle.csv)

Within that window, seven gaps longer than 1,000 cycles between consecutive consumer instruction completions totaled 41,957 cycles. Six ended in a fence. The seventh ended in a stack load at `0x80000314` while preparing the third ready poll. It requested address `0xffdefb7c` at edge 45,434, returned the ready-array base `0x10080` at edge 49,550, and took 4,116 cycles. The matching ready AMO entered the LSU at 49,570. In the separate fence trace, the producer fence lock spanned [45,345, 49,529). The common portion was 4,095 cycles. This temporal overlap localizes the wait. Isolating its causal cost requires changing the fence or arbitration policy in a controlled run. [Long completion gaps](results/rtl_core_long_gaps.csv) · [Fence transitions](results/rtl_flush.log)

## Reproduce

With the existing two-core DPI build and four-round binary, run the following in WSL from this directory. The Python decoder alone can also run against the archived trace.

```bash
python3 rtl_core_trace.py
python3 rtl_core_decode.py
```
