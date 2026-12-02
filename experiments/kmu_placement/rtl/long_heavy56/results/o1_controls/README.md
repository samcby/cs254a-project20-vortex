# Host build controls

The working RTL sweep uses the generated Verilator hot classes compiled with GCC `-O1`. The original host build used `-O0`. Both link the same observer object and device configuration. These flags affect host execution time. Device time comes from the launch and idle clock edges in each log.

From the repository root, after building the baseline observer and host:

```bash
p=experiments/kmu_placement/rtl/long_heavy56
python3 "$p/build_fast.py" --jobs 4
python3 "$p/run_rtl.py" reproduced/o1 --tiles 8 --observer long-observer-O1 --jobs 3
python3 "$p/compare_fast.py" "$p/results" reproduced/o1
```

The three 8-tile O1 controls completed in 165,446 cycles for fusion, 628,183 for PP4 and 927,204 for PP8. They recorded 0, 334,254 and 648,940 cycles with at least one L2 bank scanning, respectively. The comparison checks output verification, placement, slot flags and every per-tile timestamp.

An optional host-time experiment sampled a running PP8 model using Linux `perf_event_open`. In a three-second sample, 226 of 1,273 model-thread samples landed in the scalar floating-point wrappers or their helpers. [Software samples](host_profile_w8.csv) An extra build compiles only `dpi_float.cpp` and `rvfloats.cpp` with `-O3` in the O1 model. To reproduce a matched timing pair, use an available CPU set on the current machine:

```bash
python3 "$p/build_fast.py" --optimize-dpi
python3 "$p/bench_dpi.py" reproduced/host-time --case w4 --cpus 0-7
```

Two simultaneous PP4 runs on the same CPU set took 377.10 s (O1) and 363.38 s (O1 plus the two O3 objects), a 3.64% reduction in host wall time. Their device records matched through the final idle edge at 628,183 elapsed cycles. The archived fusion runs overlapped for part of their execution; their setup began 79 seconds apart. Host elapsed times depend on other running jobs. [PP4 timing](../dpi_bench/w4.csv) · [Fusion timing](../dpi_bench/fused.csv)
