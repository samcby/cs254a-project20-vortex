# SimX queue trace

From the repository root in Linux, use the existing paired system build and four-round device image created by the [queue controls](../results/queue_control/README.md).

```bash
tr=experiments/kmu_placement/rtl/queue_trace
python3 "$tr/simx_trace.py" "$tr/results"
python3 "$tr/simx_decode.py" "$tr/results"
```

The observer checks the SHA-256 of the archived four-round image and host executable. It compiles four read-only observers with the original SimX compiler flags and links them with unchanged model objects into a separate directory under the project's Linux work root. The app's exit code, output fields, core IDs, poll cycles, first-round duration and round-1-to-4 span match the uninstrumented execution.

The [raw log](results/simx_events.log) uses decimal cycle, PC and address values. All event timestamps are global simulator cycles. For each lane-0 atomic operation, `ISSUE` records the LSU's send to its local-memory switch, `ADMIT` records the L2 bank input-pipeline push, `COMMIT` records the LLC read/modify/write that merges the new word, and `RETURN` records the LSU unpacking the returned old word. Opcode 5 is SWAP and 6 is ADD. At L2 the hart ID encodes core, warp and lane. In this release configuration instruction UUIDs are zero. The decoder requires that each core/address/opcode key have at most one transaction outstanding, verifies the four boundaries in order, and checks the actual operands, old and new values. The paired records are in [simx_transactions.csv](results/simx_transactions.csv).

The five flags occupy separate 128-byte records. The decoder identifies the base from the start flag, computes each ready/ack address from the queue layout, and requires the expected PC, core and value at each successful transition. [simx_rounds.csv](results/simx_rounds.csv) gives the timestamps per round. The last two acknowledgment polls are empty because the producer polls only when it needs to reuse a slot.

The consumer reads its cycle counter twice near the end of round 1. Its first-round duration uses the first read at 4,646. Its published span uses the second read at 4,740 and the last-round read at 10,192. The resulting interval is 5,452 cycles. In this interval the LSU block's fence lock was engaged for two cycles on the producer and six on the consumer, without overlap. On each lock, pending reads had drained and the output could accept the fence the next cycle. No LLC bank called `processFlush` within the interval. The same observer recorded bank scans after the interval, starting at 10,924. These observations distinguish kernel FENCE behavior from the processor's separate cache-flush operation. [Fence intervals](results/simx_fences.csv) · [Host validation](results/simx_host.log)
