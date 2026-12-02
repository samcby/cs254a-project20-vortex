# 用原 SimX 设备镜像复测跨核流水线

这一组专门检验[原 56 FMA 长度扫描](../../../../unified_evaluation/tile_stream/dense/RESULTS.md)中 96 个 tile 附近的性能交叉。核 0 每算完一块 GEMM 都向核 1 发布 ready，核 1 的八个 warp 做 ReLU 和每元素 56 次 FP32 FMA，每块结束后回传 ack。普通融合让两颗核交替负责整个 tile。矩阵大小为 M = 16 × tile 数、N = 128、K = 256，随机种子为 1。64、92、96、128 个 tile 各自独立启动。

两种后端和全部长度使用原设备镜像 `80fed97a5da60018996715431ce8ed0824c47ba57f2357679a1c8daa898ebc7e`。宿主程序仅增加两个环境变量，将已分配的输出地址和 tile 个数告诉被动 RTL 观察器。双核、每核八个 warp、32 个 lane、DXA、TCU、共享 L2 及旁路私有 D-cache 与原工作点对应。RTL 的标量浮点和张量点积使用 DPI 算术后端，指令发射、同步与访存由 Verilated RTL 执行。

### 96 块时两个后端给出了不同的映射选择

| 输出 tile 数 | SimX 普通融合 | SimX 跨核 | RTL 普通融合 | RTL 跨核 | RTL 跨核／融合 |
|---:|---:|---:|---:|---:|---:|
| 64 | 1,270,000 | 1,279,183 | 1,286,040 | 9,275,402 | 7.21× |
| 92 | 1,825,839 | 1,829,582 | 1,844,516 | 13,106,941 | 7.11× |
| 96 | 1,911,586 | 1,905,265 | 1,931,573 | 13,899,960 | 7.20× |
| 128 | 2,555,415 | 2,531,015 | 2,574,889 | 18,524,524 | 7.19× |

96 块时，同一份镜像在 stock timing SimX 上，跨核流水线领先普通融合 6,321 周期。在同样的输入和放置下，RTL 上普通融合耗时 1,931,573 周期，跨核耗时 13,899,960 周期，是普通融合的 7.20 倍。两种映射都通过 196,608 个元素的 CPU 对照，分别由两核各执行 98,304 个张量微操作，或由生产核独自执行 196,608 个。普通融合在两个后端的总周期只相差 1.05%。

RTL 差额 11,968,387 周期中，11,947,970 周期落在 L2 有 bank 正在扫描的窗口，占 99.83%。其余 20,417 周期是两种映射的非扫描周期差额。最后一个输出写请求到设备空闲分别为 1,673 和 14,750 周期，只能解释总差额的一小部分。这里按实际运行状态拆分周期；去除扫描会如何改变其他工作的重叠，需要另行实验。

从 64 块增加到 128 块，两个独立 RTL 启动的总周期差除以新增的 64 块，普通融合平均每新增一块用 20,138 周期，原逐块协议的跨核流水线用 144,518 周期。两种映射都包含启动与排空。128 块时，跨核依然晚 15,949,635 周期，其中 15,929,821 周期（99.88%）对应 L2 扫描差额。在这四个实测规模内，原启动方式并未使跨核在 RTL 上追平普通融合。[总周期](results/comparison.csv) · [扫描与排空](results/metrics.csv) · [760 条逐块 RTL 记录](results/tile_events.csv)

### 验证与计时

原宿主逐元素对照 CPU，检查两个 CTA 的实际核编号与处理的 tile 数。跨核模式检查最后两槽的 GEMM 值及 ready/ack，普通融合检查两个槽都保留初始 NaN 和零标志。每次 RTL 的整行 VERIFY（包含输出 hash）必须与相同规模的 SimX 归档一致。独立重跑 stock timing SimX 会进一步比较 STAGE 和 BALANCE 中的全部计数与周期。[SimX 原始日志](../../../../unified_evaluation/tile_stream/dense/results/)

RTL 端到端周期取启动第一拍至设备返回空闲。SimX 沿用历史宿主的 MCYCLE 差值，其中包括收尾与 cache flush。比较各自后端内的跨核／融合耗时比。逐 tile 进度取对应输出范围最后一次 SIMD 输出写请求在 LSU 被接受的边沿，直到最终 idle 的距离单独记录。每个 tile 需要恰好 64 条请求、观察到的 core 与期望映射一致、每个目标 PC 在相同设备反汇编中均为 store。L2 指标对四个 bank 的扫描周期取并集。表中八次 RTL 均使用同一个 O1 构建，其生成的硬件模型和观察器与[八块对拍](../results/o1_controls/README.md)相同。

### 复现

从仓库根目录运行 `python3 experiments/kmu_placement/rtl/long_heavy56/legacy/analyze.py` 可用归档日志重算三张 CSV 表。64 块普通融合另外在原 O0 模型上独立完整执行。两次运行的开始、空闲、扫描、全部 64 块的首末写请求和宿主结果完全一致。[O0 日志](results/n64_s1_fused_rtl.log) · [O1 日志](results/rtl/n64_s1_fused_rtl.log)

要从头仿真，先准备[原始 56 FMA SimX 构建](../../../../unified_evaluation/tile_stream/dense/RESULTS.md)与[双核 RTL 构建](../../SYSTEM.md)，在 Linux shell 中选择一个新的输出目录。宿主与原镜像分目录放置，生成后会核对设备二进制 SHA-256 与宿主构建配置。

```bash
p=experiments/kmu_placement/rtl/long_heavy56
out="$PWD/reproduced-long-legacy"
python3 "$p/prepare_model.py"
bash "$p/legacy/build_host.sh" "$out"
python3 "$p/legacy/check_simx.py" --out "$out" --tiles 64 92 96 128 --jobs 2
python3 "$p/legacy/run.py" --out "$out/rtl" --tiles 64 92 96 128 --jobs 4
python3 "$p/legacy/analyze.py" --out "$out"
```

脚本接受独立输出目录。对于已有同一配置构建，`build_host.sh "$out"` 将反汇编写到该目录，SimX 和分析脚本使用 `--out "$out"`，RTL 运行脚本使用 `--out "$out/rtl"`。每个 RTL 子进程的默认墙钟上限为 86,400 秒；`--jobs 1` 可串行运行。`results/comparison.csv` 按长度汇总，`metrics.csv` 记录扫描、输出进度和排空，`tile_events.csv` 保留每个 tile 的区间。
