# 双槽 GEMM–ReLU 队列：逐块发布与成对发布

问题是四个 GEMM warp 能否把两个 tile 的可见性同步合在一起做。对照版本中，每个 warp 写完一个 tile 就执行一次内存屏障，四个 warp 到齐后，leader 发布这个 tile 的 `ready`。成对发布版本中，每个 warp 先写两块，再执行一次屏障。四个 warp 到齐后，leader 先后发布这两块各自的 `ready`。消费核仍逐块轮询、做 ReLU、写回、发 `ack`。生产者每次复用槽前仍检查该槽旧一代的 `ack`。[生产核改动](publish_pair.patch)

两个版本都用 M=64、N=128、K=16、seed=1，生成四个 64×32 的 tile。核 0 的四个 warp 做 GEMM，核 1 的一个 warp 做 ReLU，两个 8 KiB 槽位于共享 L2。双核 Verilator 模型的点积使用 DPI，缓存、LSU、DXA 和张量指令发射走 RTL。分别在新进程中以 `split 16 1 0,1` 运行。两次测量的宿主程序、RTL 模型和观察器相同，测量窗口都是设备启动到设备返回空闲。[系统配置与原始基线](../SYSTEM.md) · [镜像校验值](results/images.sha256)

## 正确性

两种发布策略在 SimX 和 RTL 上均通过 CPU 逐元素校验。8,192 个输出的哈希都是 `8943531074603557669`；两槽中最后保留的 4,096 个原始 FP32 GEMM 值全部匹配参考结果，最终 ready 和 ack 在槽 0 为 3、槽 1 为 4。两版都有四块从核 0 传到核 1，全部 512 个张量微操作都由核 0 发射。[逐块 RTL 日志](results/rtl_single.log) · [成对 RTL 日志](results/rtl_pair.log) · [逐块 SimX](results/simx_single.log) · [成对 SimX](results/simx_pair.log)

独立的 RTL LSU 观察器用反汇编匹配每个 tile 的 64 条 SIMD 浮点存储指令，再用 L2 原子事件对齐槽和代际。成对版中，生产核在第 57,383 周期成功读到槽 0 的旧 ack，第 57,856 周期才发出对该槽的首次覆盖；槽 1 对应为 74,290 和 74,762。两次相差 473 和 472 周期。成对版的两批数据中，第二块均已发出最后一条槽写指令，随后生产核才发布该批的第一个 ready。[逐槽写入与代际顺序](results/slot_stores.csv)

## RTL 对照

所有时刻以各自的设备启动为零点。发布取生产核的原子写在 L2 提交的时刻，成功读取取消费核第一次在 L2 读到对应序号的时刻。扫描周期按“至少一个 bank 在扫描”计数，同一拍只算一次。

| 指标 | 逐块发布 | 两块一起发布 | 成对减逐块 |
| --- | ---: | ---: | ---: |
| 首个 ready 发布 | 38,687 | 40,893 | +2,206 |
| 消费核首次读到首个 ready | 38,707 | 40,959 | +2,252 |
| 首个 ready 发布至设备返回空闲 | 164,701 | 96,707 | −67,994 |
| 生产核 fence 次数 | 16 | 8 | −8 |
| 消费核 fence 次数 | 8 | 8 | 0 |
| 每个 L2 bank 开始扫描的次数 | 78 | 45 | −33 |
| 至少一个 L2 bank 在扫描的周期 | 162,731 | 93,886 | −68,845 |
| 所有 L2 bank 都未扫描的周期 | 40,657 | 43,714 | +3,057 |
| **设备端到端周期** | **203,388** | **137,600** | **−65,788** |

成对发布将端到端周期降低 32.35%，加速比为 1.48×。按缓存状态拆分，扫描减少 68,845 周期（42.31%），同期非扫描时间增加 3,057 周期。按发布划分，第一次发布晚了 2,206 周期，之后至设备完成缩短 67,994 周期。这是对同一个 65,788 周期净收益的两种分解。[两版计数器](results/summary.csv) · [逐项差额](results/comparison.csv)

## 第一块为何晚发布、早完成

逐块版中，消费者处理 tile 0 时，生产核正要单独发布 tile 1。在消费者首次读到 tile 0 的 ready 到发布 ack 的 46,128 周期内，生产核有 30,270 周期在等 fence，L2 有 37,580 周期在扫描。成对版中的两条 ready 只相隔 113 周期；消费核处理 tile 0 的窗口里，生产核等 fence 的周期降为 0，L2 扫描降到 8,342 周期，消费核自身的 fence 从 8,447 变为 8,453 周期。第一次 ack 因此从 84,835 提前到 57,368。最后一块的消费窗口在两版中恰好都是 16,041 周期。[四块的 ready、ack 与扫描窗口](results/handoffs.csv)

这次测量展示了成对发布对短 K、四个 tile、一个 ReLU warp 的作用。普通融合在上一轮的同一配置下耗时 10,859 周期，该基线未在本轮重跑。[同配置普通融合测量](../gemm_trace/README.md)

固定两块一起发布后，接下来的[消费核确认粒度实验](../batched_ack/README.md)测量了合并 ack 对扫描、等槽和端到端时间的影响。

## 复现

从仓库根目录，在装有 Python 3.10 或更高版本的环境中执行以下命令，可以从归档日志复核时间与正确性。第二条分析还会读取上次同一逐块镜像的 LSU 追踪，并逐条核对它与本次逐块重跑的 L2 原子事件。

```bash
p=experiments/kmu_placement/rtl/batched_publish
python3 "$p/analyze.py" "$p/results"
python3 "$p/slot_reuse.py" "$p/results"
```

重跑仿真需先按[系统构建说明](../SYSTEM.md)准备 Vortex v3.0 的双核环境和仓库对应的工具链。以下命令在 WSL 中运行，结果写入单独目录。

```bash
p=experiments/kmu_placement/rtl/batched_publish
out="$PWD/reproduced-batched-publish"
base="${PROJECT20_WORK_ROOT:-$HOME/cs254a/project20}/kmu-placement-rtl/vortex/build32-rtl-placement-system/tests/regression"
bash "$p/build.sh" "$out"
python3 "$p/check_runs.py" simx "$out"
python3 "$p/run_rtl.py" prepare
python3 "$p/run_rtl.py" single --out "$out"
python3 "$p/run_rtl.py" pair --kernel "$base/spatial_gemm_publish_pair/kernel.vxbin" --out "$out"
python3 "$p/check_runs.py" prepare-lsu
python3 "$p/check_runs.py" pair-lsu "$out"
python3 "$p/analyze.py" "$out"
python3 "$p/slot_reuse.py" "$out"
```

如需重新采集逐块版本的 LSU 追踪，可在完成 `prepare-lsu` 后运行 `python3 experiments/kmu_placement/rtl/gemm_trace/core_run.py split "$out"`，然后给 `slot_reuse.py` 加上 `--single-core-trace "$out/rtl_core_split.log.gz"`。
