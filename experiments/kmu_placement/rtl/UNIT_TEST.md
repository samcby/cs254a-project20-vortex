# Two-core KMU routing test

The Verilator test connects the actual `VX_kmu` to a `VX_kmu_bus_arb` with one input and two outputs. Two ready/valid sinks stand in for the cores. At each transfer the scoreboard checks the destination, request kind, launch context, CTA coordinates, grid dimensions and end-of-packet flag. It also verifies the number of accepted CTAs and that the launch retires. This test exercises the dispatch path. Kernel execution and arithmetic require the full-system test.

## Reproduce

Run these commands from the project repository root in the existing Linux Vortex environment. The scripts default to `$HOME/cs254a/project20` and its `tools-v3.0.1` toolchain. To use different roots, set `PROJECT20_WORK_ROOT` and `PROJECT20_TOOLCHAIN_DIR`.

```bash
rtl=experiments/kmu_placement/rtl
bash "$rtl/prepare.sh"
bash "$rtl/run_unit.sh" /tmp/kmu-rtl-unit
cat /tmp/kmu-rtl-unit/test.log
```

The passing run prints `RESULT cases=11 handshakes=23 stalled_edges=21` and `PASSED!`. The build log records the Verilator version, Vortex commit and hashes of the three RTL sources and testbench.

| Cases | What the test observes |
| --- | --- |
| Default, forward, reverse | Default sends consecutive CTAs to core 0 then 1. Forward requests cores 0 then 1 and reverse requests cores 1 then 0. The first forward CTA waits 7 edges. The reverse CTAs wait 9 and 5 edges. During all 21 blocked edges the opposite sink is ready, the requested destination and payload remain stable, and no transfer occurs. |
| Default launch immediately after reverse | With no new pair write, the next launch accepts CTA 0 on the available core 0. |
| Duplicate IDs, out-of-range ID, zero ID | Each malformed pair falls back to the ordinary ready-core policy. |
| Three-CTA grid, then an ordinary launch | The unsupported grid falls back, and the pair is consumed by that launch. The next launch also uses the ordinary policy. |
| Two-CTA cluster, then an ordinary launch | Both CTAs stay on the same core with the packet ending on the second CTA. The next launch dispatches its two independent CTAs normally. |

## Negative control

For an existing `kmu-placement-v3/vortex` checkout from the SimX experiment, the software-visible DCR name exists but the KMU and its launch router still use upstream RTL. Run the same testbench there with a separate build directory.

```bash
work=${PROJECT20_WORK_ROOT:-$HOME/cs254a/project20}
PROJECT20_KMU_UNIT_BUILD="$work/kmu-placement-unit-control" \
  bash "$rtl/run_unit.sh" /tmp/kmu-rtl-control "$work/kmu-placement-v3/vortex"
```

This command intentionally exits with an assertion: after the default launch passes, the first forward CTA appears on core 1 while the requested core 0 is blocked. The captured observation is in [control_expected_failure.log](results/unit/control_expected_failure.log). The patched run is in [test.log](results/unit/test.log).
