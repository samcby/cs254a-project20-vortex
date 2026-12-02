# Two-core placement in a complete Vortex model

This test sends placement requests through the host API, command processor and KMU. First, a two-CTA kernel stores the physical core ID of each CTA in device memory. Then two persistent CTAs compute GEMM and ReLU through the existing two-slot L2 queue. Each test issues four launches on one open device. The requested mappings are default, forward, reverse and default again. The last launch omits the placement command.

The model uses 2 cores, 8 warps per core, 32 lanes, issue width 4, DXA, warp-group TCU and a shared L2 with private data caches disabled. The GEMM uses FP16 inputs, FP32 accumulation, seed 1 and dimensions M=64, N=128, K=16. Four 64×32 output tiles exercise each queue slot twice. The host checks all 8,192 ReLU outputs against a CPU reference, the last raw GEMM tile in each slot, both ready/ack sequence numbers, the core IDs, tile counts and per-core TCU dispatch counts. The smaller ID probe also checks guard words around both results.

## Reproduce

Use the repository's Vortex v3 toolchain and populated third-party dependencies. The checkout must be at commit `7fe19369587c087f902c3e2bc2add612aa910a95`. By default the scripts use `$HOME/cs254a/project20` for the work root and its `tools-v3.0.1` subdirectory for the toolchain. Override these with `PROJECT20_WORK_ROOT` and `PROJECT20_TOOLCHAIN_DIR` if needed.

Run from the project repository root in Linux. The scripts create a separate patched checkout and build directory on the Linux filesystem. Use an empty output directory to keep logs from different runs separate.

```bash
rtl=experiments/kmu_placement/rtl
out="$PWD/reproduced-kmu-system"
bash "$rtl/prepare.sh"
bash "$rtl/system.sh" prepare "$out"
bash "$rtl/system.sh" simx "$out"
bash "$rtl/system.sh" compact "$out"
bash "$rtl/system.sh" dpi "$out"
bash "$rtl/system.sh" fused-control "$out"
python3 "$rtl/verify_system.py" "$out" rtlsim_dpi
```

Both drivers load the same `kernel.vxbin`, archived by SHA-256 in `system-results/kernel.sha256`. The `*_verilator.stamp` files contain the actual compile-time selectors, including the scalar FPU DPI choice made for simulation. The generic `effective.txt` is captured before the RTL build adds its simulation defines. The compact model has two cores, 4 warps and 4 lanes. It runs the physical-ID probe, which uses two single-thread CTAs. The larger DPI model uses 8 warps and 32 lanes per core and runs both tests. Its WGMMA unit uses the official `VX_tcu_fedp_dpi` dot-product model. The KMU, DXA, WGMMA issue and operand handling, memory system and queue protocol remain in the Verilated design.

The verifier writes one row per GEMM launch to `system_rtlsim_dpi.csv`. It records per-core MCYCLE deltas, physical placement, per-core TCU dispatch counts and an output hash. Full run logs also retain numerical, slot and flag error counts. In RTL, each core's scheduler advances MCYCLE while the core is busy. The two values can differ. This test measures functional placement and communication on a short stream.

The original TFR tensor arithmetic backend can be built separately with `bash "$rtl/system.sh" build-rtl "$out"`, then run with `bash "$rtl/system.sh" rtl "$out"` and checked with `python3 "$rtl/verify_system.py" "$out" rtlsim`. On this 31 GiB WSL machine the first two-core TFR elaboration reached 27.0 GiB peak RSS, with the process using 5.8 GiB of swap at the time it was stopped. A second attempt using one Verilator front-end thread and reduced inlining was also stopped under memory pressure. The compact and DPI models have their own build directories and config stamps.

## Recorded functional checks

With both models the CPU reference hash was `8943531074603557669`. Each four-tile split launch checked 8,192 post-ReLU values, the raw payload in both reused queue slots and all four final sequence flags. The table uses physical core order in the last two columns.

| CPU-checked run | GEMM / ReLU cores | Core 0 / 1 TCU dispatches | Core 0 / 1 busy cycles (RTL) |
|---|---|---|---|
| Ordinary fusion | Both cores compute GEMM and ReLU | 256 / 256 | 10,831 / 10,855 |
| Default split, first launch | 0 / 1 | 512 / 0 | 176,554 / 203,386 |
| Requested forward split | 0 / 1 | 512 / 0 | 176,552 / 203,384 |
| Requested reverse split | 1 / 0 | 0 / 512 | 207,793 / 180,961 |
| Unpinned split after reverse | 1 / 0 | 0 / 512 | 207,631 / 180,786 |

The ID probe completed all four launches in one process on each model. The RTL probe returned 0/1, 0/1, 1/0 and 1/0. The arbiter advances its round-robin pointer after each accepted final beat, including explicitly placed CTAs. The unpinned launch following the reverse launch can therefore start on core 1. The unit test checks the one-shot placement hint directly by changing the ready cores.

The initial RTL GEMM batch reached its 600-second aggregate host limit after the first launch had completed. The explicit forward row was rerun independently. The reverse launch and its subsequent unpinned launch share one device in a separate process. The verifier records the log and within-process index for each result. The complete-sequence reproduction command allows 3,600 seconds. Vortex emits a warning after 10 wall-clock seconds without command retirement, which also occurred in successful runs.

## Optional queue diagnostics

The `two-tiles` phase uses the same AMO kernel image and M=64, N=64, K=16. Each output slot is used once. The `fenced-control` phase uses four tiles and a separate image. It changes only the queue flag operations to a release fence plus aligned store and an aligned load plus acquire fence. It retains the GEMM, activation, slot data and CPU checks. Use `bash "$rtl/system.sh" two-tiles "$out"` and `bash "$rtl/system.sh" fenced-control "$out"` after building the DPI model. Both comparisons passed in SimX. The first RTL attempts had 120-second and 180-second wall-clock limits respectively, and neither produced a readback in that window. The files with `120s` and `180s` in their names preserve these bounded attempts.

The `progress` phase links a separate simulator wrapper against the existing generated RTL objects and samples both schedulers every 10,000 simulation cycles. The scheduler PC is the next fetch address and can advance past an instruction before it completes. For example, in the original four-tile kernel, core 1 at `0x800004e4` is at the branch back to the ready-flag polling instruction. For core 0, `0x800009ac–0x800009b8` are payload stores. The next two instructions at `0x800009bc` and `0x800009c0` are the fence and CTA barrier before publication. These periodic samples locate each warp within the code region. Per-instruction stall attribution requires finer tracing.
