# Cross-core queue and atomic controls

These tests share the two-core SimX and DPI-TCU RTL models built by `rtl/system.sh`. Both run the same input and image within each experiment. The queue uses eight warps per core, 32 lanes per warp, shared L2 and a bypassed L1 data cache. These controls execute integer operations.

## Single CTA, one active lane

Both backends retired all five kernels on core 0. The initial word was 11. The device's final ordinary load after a fence and the host readback agreed in every case.

| Operation | Returned values | Final word |
| --- | --- | ---: |
| Ordinary load and store of 37 | 11 | 37 |
| AMOADD(+0) | 11 | 11 |
| AMOSWAP(37) | 11 | 37 |
| AMOSWAP(37) with destination register x0 | discarded | 37 |
| AMOADD(+0), AMOSWAP(23), AMOADD(+0), AMOSWAP(37) to x0 | 11, 11, 23, discarded | 37 |

The [SimX](simx_atomic_roundtrip.log) and [RTL](rtlsim_atomic_roundtrip.log) logs give the observed values. The host initialized unused result fields to `0xdeadbeef` (3735928559). The kernel and host hashes are in [atomic_images.sha256](atomic_images.sha256).

## Two CTAs and two queue slots

A 32-lane producer writes each payload then publishes its sequence number with AMOSWAP. A 32-lane consumer polls via AMOADD(+0), checks each word, computes per-lane sums and acknowledges that sequence. Before reusing a slot the producer waits for its previous acknowledgment. The host checks completion, distinct core IDs, values, digests, per-lane work counts and the final ready/ack sequences for both slots.

For the original 32 rounds, SimX completed both payload sizes on cores 0 and 1, with all error counters zero. First-round and last-24-round cycle counts were 3,077 and 42,294 for an empty payload, and 3,809 and 52,093 for 37 words per round. Both RTL processes reached the 240-second wall-clock limit before returning queue counters. The driver snapshots at ten seconds show sequence 25, target 26 and queue error 0. These observations establish the missing host completion within the time budget. They leave the device round, wait location and possible later completion undetermined. [Empty payload](rtlsim_w0.log) · [37 words](rtlsim_w37.log)

In the four-round test each slot is reused once. Both backends completed four publications on core 0 and four acknowledgments on core 1 with zero timeouts and zero errors in all five checks. Both slots finished with the expected ready and acknowledgment sequence numbers, 3 and 4. With 37 words per round the 32 lanes transferred 148 words in total, including a partial second pass through the lanes. Both backends used the same [four-round image](short_images.sha256).

| Words per round | Backend | Cycles to complete round 1 | Cycles from completion of round 1 through round 4 | Run log |
| ---: | --- | ---: | ---: | --- |
| 0 | SimX | 3,251 | 5,452 | [Raw output](simx_four_w0.log) |
| 0 | RTL | 24,226 | 48,100 | [Raw output](rtlsim_four_w0.log) |
| 37 | SimX | 3,636 | 6,490 | [Raw output](simx_four_w37.log) |
| 37 | RTL | 24,715 | 48,825 | [Raw output](rtlsim_four_w37.log) |

The consumer measures both intervals on its own cycle counter. Both RTL runs emitted a command-retirement warning at ten wall-clock seconds and subsequently returned success within the 180-second budget.

## Reproduce

From the repository root, start with the two runtimes built by `rtl/system.sh`. The 32-round control uses the image built by `experiments/cross_core_queue/run_warp.sh`. The script checks its SHA-256 before every run. The short queue and atomic probes compile in their own Linux directories using the existing system libraries.

```bash
rtl=experiments/kmu_placement/rtl
out=/tmp/kmu-queue-control
bash "$rtl/run_queue_probe.sh" "$out" build
bash "$rtl/run_queue_short.sh" "$out" build
for backend in simx rtlsim; do
    for op in plain add0 swap swap_x0 roundtrip; do
        bash "$rtl/run_queue_probe.sh" "$out" "$backend" "$op"
    done
    for words in 0 37; do
        bash "$rtl/run_queue_short.sh" "$out" "$backend" "$words"
        bash "$rtl/run_queue_control.sh" "$out" "$backend" "$words"
    done
done
```

Set `PROJECT20_QUEUE_TIMEOUT` in seconds to change the 32-round wall-clock limit. It leaves device poll counts and simulated cycles unchanged.
