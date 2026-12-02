# 八块双核 RTL：K=256 的 GEMM 和 56 次 FMA 后处理

本实验把[上一轮八块短流](../factorial_eight_fused/README.md)的 GEMM 从 K=16 增至 K=256，并在每个元素的 ReLU 后执行 56 次存在数据依赖的 FP32 FMA。八块均为 64×32，输入矩阵的 M=N=128。每次后处理按 `y = fma(y, 0.984375f, 0.03125f)` 更新一个寄存器，无额外输入张量。这是用于控制计算量的合成算子。[后处理实现](../../../unified_evaluation/stage_balance/post.h)

| 配置 | 普通融合 | 跨核成对发布、成对确认（PP） |
| --- | --- | --- |
| 双核分工 | 两核按奇偶各算四块，各自做 GEMM、ReLU 和 FMA | 核 0 做全部 GEMM，核 1 做全部 ReLU 与 FMA |
| warp 分配 | 每核四个工作 warp | 核 0 的 CTA 预留八个 warp，前四个做 GEMM；核 1 的八个 warp 分摊元素 |
| 中间结果 | 留在寄存器并写出最终 Y | 两个各 8 KiB 的全局内存槽经共享 L2 交接原始 GEMM tile |
| 同步 | 核内输入缓冲的 barrier | 另有每块获取、每两块释放的屏障，每个槽独立的 ready/ack 序号 |

两个入口位于同一设备镜像，使用同一个宿主、相同输入和相同 RTL 观察器。普通融合使用默认分派，PP 显式请求 0/1 的 CTA 放置，检查实际执行核心。每核 8 个硬件 warp、32 个 lane、发射宽度 4，启用 DXA 和 TCU，共享 L2，关闭私有 D-cache。两轮使用同一份双核 Verilated 模型与观察器。标量浮点和张量点积采用 Vortex 的 DPI 后端，发射、操作数、访存与同步通路走 RTL。[模型编译参数](../system-results/rtlsim_dpi_verilator.stamp) · [内核及宿主改动](heavy.patch)

## 验证与计时

每个映射都计算 16,384 个最终值。主机用整数点积和 FP32 的 `std::fma` 做逐元素校验；独立 Python 参考逐步舍入至 FP32，生成原始 GEMM 和后处理结果。普通融合应保持两个未用槽的 NaN 及零标志；PP 应留下 tile 6、7 的原始 GEMM 值，两个 ready 和 ack 序号均应为 7、8。[独立数值参考](reference.py) · [金标准摘要](results/gold.txt)

设备周期取各自的 `RUN_BEGIN` 到 `RUN_END busy=0`，含启动和收尾。L2 扫描周期为至少一个 bank 正在扫描的拍数，四个 bank 同时扫描只算一拍。LSU 的 fence_lock 可与扫描重叠。逐块输出进度采用每块最后一条最终 Y 写请求被 LSU 接受的时刻，最终完成仍以设备空闲为准。

两次 RTL 均完成了 16,384 个输出的逐元素校验，输出哈希相同，为 `10717481984264398632`。普通融合的偶数块由核 0 写、奇数块由核 1 写；PP 的全部最终输出由核 1 写。两组的张量微操作总数均为 16,384。独立核对设备反汇编与退休事件，两个映射各有 28,672 条满 32 lane 的 `fmadd.s` 退休，即 **917,504 次有效元素 FMA**。其中普通融合每核执行 458,752 次，PP 全部在核 1。八块中每块最终输出的 64 条 SIMD 写请求均核对了 lane 0 的地址与数值。PP 还核对了每块原始 GEMM 的 64 次写槽和 64 次读槽，六次覆盖前均已收到旧 ack，每对的两块输出都发起写回后才发第一个 ack。[FMA 退休计数](results/fma_commits.csv) · [逐块输出与槽次序](results/tile_progress.csv)

## 八块实测

| RTL 工作负载 | 普通融合 | 跨核 PP | PP / 融合耗时 | PP 多用周期 |
| --- | ---: | ---: | ---: | ---: |
| K=16，ReLU，1 个消费 warp | 16,588 | 265,106 | 15.98× | 248,518 |
| K=256，ReLU + 56 FMA，8 个消费 warp | **165,561** | **962,190** | **5.81×** | **796,629** |

相对倍率缩小，绝对差额增加了 **548,111 拍**。普通融合处理重负载时，耗时增至轻负载的 9.98 倍；PP 增至 3.63 倍。重载 timing SimX 的宿主 MCYCLE 读数分别为 163,641 与 260,788（1.59×）。SimX 的计数覆盖启动前到事件等待返回的区间，RTL 表中的设备边沿不含主机操作。[RTL 指标](results/comparison.csv) · [跨负载对照](results/workload_comparison.csv) · [SimX 计数](results/simx_counters.csv)

### 为什么跨核仍慢

**796,629 拍的差额中，690,024 拍（86.62%）落在 L2 扫描，另有 106,605 拍的非扫描差额。** 普通融合在设备计时区间内没有 L2 扫描。PP 的每个 bank 启动了 330 次扫描，轻负载时是 84 次。所有扫描都发生在某一个核的 LSU 等待内存屏障期间。下表按同一拍的硬件状态计数，两核等待屏障的时间在这些实测中没有重叠。[逐核屏障与扫描交集](results/fence_windows.csv)

| PP 运行 | 生产核进入屏障等待次数 | 期间 L2 扫描周期 | 消费核进入屏障等待次数 | 期间 L2 扫描周期 |
| --- | ---: | ---: | ---: | ---: |
| 轻负载 | 16 | 125,260 | 12 | 50,136 |
| 重负载 | 16 | 113,286 | 96 | 576,738 |

重载的八个消费 warp 每个都执行八次获取屏障和四次成对释放屏障。消费核屏障窗口内的扫描比轻负载多 526,602 拍，生产核窗口内则少 11,974 拍。相抵后扫描差额扩大 **514,628 拍**，占两轮绝对差额增量的 **93.89%**。屏障等待时其他 warp 仍可推进；重载 PP 有 2,902 条满 32 lane 的 FMA 指令恰在消费核屏障窗口内退休。这些观察定位了时间花在哪些状态，单独改变消费 warp 数或屏障策略才能量出各自的净代价。

差距持续出现在中段。以每两块的最后一条输出写请求为界，首对之后的三对，普通融合分别用 **39,383、39,832、38,583** 拍，PP 分别用 **228,921、237,956、232,691** 拍。最后一次输出写请求到设备空闲分别只占 1,702 和 6,476 拍。此处同时改变了 K、后处理强度和消费 warp 数；早期长流 SimX 的 56-FMA 门槛还使用逐块交接。八块的成对协议实验单独回答这一个工作点。[逐对进度与排空](results/pair_progress.csv) · [长流 SimX 的条件](../../../unified_evaluation/tile_stream/fma_sensitivity/RESULTS.md)

![八块双核的周期差额和逐块输出进度](results/heavy_comparison.png)

## 复现

在仓库根目录使用 Python 3.10+。以下命令从归档日志重新生成表格，最后一条加 `--plot` 可重新绘图，需要 Matplotlib。

```bash
p=experiments/kmu_placement/rtl/eight_heavy56
python3 "$p/analyze.py" "$p/results"
python3 "$p/tile_progress.py" "$p/results"
python3 "$p/compare_workloads.py" "$p/results" --plot
```

从头运行需先按[八块 PP 镜像与宿主的构建说明](../factorial_queue_eight/README.md)准备 Vortex v3.0、原始应用及双核 DPI 观察器。下面的脚本在 Linux/WSL 单独构建本次应用并跑两组 timing SimX，然后并行启动两个独立 RTL 进程。

```bash
p=experiments/kmu_placement/rtl/eight_heavy56
out="$PWD/reproduced-eight-heavy56"
bash "$p/build.sh" "$out"
python3 "$p/run_rtl.py" "$out" --jobs 2
python3 "$p/analyze.py" "$out"
python3 "$p/tile_progress.py" "$out"
python3 "$p/compare_workloads.py" "$out" --plot
```

固定这组重载、双槽和成对交接后，[消费侧四个与八个工作 warp 的同镜像对照](../eight_heavy56_w4/README.md)单独测量参与 warp 数对 L2 扫描与设备时间的影响。
