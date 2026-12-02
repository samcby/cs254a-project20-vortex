# 八块 GEMM–ReLU 的双核 RTL 对照：普通融合与成对交接

在 M=N=128、K=16 的八块短流上，双核普通融合用 **16,588 周期**完成，上一轮最快的跨核方案用 **265,106 周期**，后者耗时为前者的 **15.98 倍**。普通融合让两个核各负责四块，各自完成 GEMM，在寄存器中做 ReLU 后直接写最终结果。跨核方案（PP）让核 0 承担八块 GEMM，核 1 承担八块 ReLU，两端通过共享 L2 的两个槽每两块发布和确认一次。[同口径指标](results/comparison.csv) · [八块交接策略原始实验](../factorial_queue_eight/README.md)

## 对照与正确性

本次新跑普通融合，跨核数据来自已归档的八块 PP 原始日志。两者使用同一主机可执行文件、同一份 PP 设备镜像中的不同入口、同一双核 RTL 配置和同一观察器，四项 SHA-256 均匹配。每核 8 个硬件 warp、32 lane、发射宽度 4，启用 DXA、TCU 和共享 L2，旁路私有 D-cache。张量点积使用 DPI 模型，发射、操作数处理、KMU、LSU 和缓存由 RTL 仿真。宿主对普通融合使用默认放置，对跨核方案显式请求核 0/1。记录的 CTA 与物理核对应关系均为 0→0、1→1。计时各自从启动边沿到设备空闲，包含收尾，排除主机准备与读回。[设备及硬件输入](results/rtl_fused.log) · [PP 对照日志](../factorial_queue_eight/results/rtl_pp.log)

两组均逐元素通过 16,384 个 FP32 输出的 CPU 校验，输出哈希为 `15631502380917375781`。普通融合的两个队列槽保持初始 NaN，ready/ack 均为 0；PP 通过两槽最终数据与序号检查。两组的张量微操作总数同为 1,024。逐条核对最终输出的 SIMD 写指令，每个策略每个 tile 均有 64 次写请求，每条请求的 lane 0 地址和 FP32 操作数与 CPU 参考一致。普通融合的偶数块由核 0 写，奇数块由核 1 写；PP 八块输出均由核 1 写。[逐 tile 输出记录](results/output_tiles.csv)

## 周期差在哪里

| RTL 指标 | 普通融合 | 跨核 PP |
| --- | ---: | ---: |
| 启动 → 空闲 | 16,588 | 265,106 |
| 平均周期 / tile | 2,073.50 | 33,138.25 |
| 任一 L2 bank 正在扫描的周期 | 0 | 175,396 |
| 所有 L2 bank 均未扫描的周期 | 16,588 | 89,710 |
| 任一核正在等待 LSU 内存屏障的周期 | 0 | 179,234 |
| 核 0 / 核 1 的 TCU 发射数 | 512 / 512 | 1,024 / 0 |
| 首个完整 tile 的最后一次输出写请求 | 7,228 | 53,446 |
| 全部输出的最后一次写请求 | 15,145 | 258,476 |
| 最后一次输出写请求 → 空闲 | 1,443 | 6,630 |

八块的总差额为 **248,518 周期**。按硬件状态逐拍拆开，**175,396 拍（70.58%）**来自扫描窗口的差异，其余 **73,122 拍**来自非扫描窗口。PP 的所有扫描都发生在至少一核等待内存屏障期间，扫描和屏障计数会重叠。非扫描部分还包含不同的 GEMM 核分配、槽中间值的读写、轮询和收尾，目前的计数无法拆出它们各自的独立代价。扫描周期描述缓存状态，不能换算为片外传输字节。[差额计算](results/gap.csv)

从程序进度看，普通融合在第 16,588 拍已经返回空闲，PP 直到第 41,314 拍才发布第一块 ready。第 53,446 拍，PP 才发出第一块的最后一条最终输出写请求。图右侧按 tile 编号绘制这个 LSU 请求时刻，它早于相应写入最终完成的时刻。两种方式的总耗时统一取设备返回空闲的边沿。[PP 交接时间线](../factorial_queue_eight/results/handoffs.csv)

![八块普通融合与跨核 PP 的总周期和逐块输出写请求](results/eight_tile_comparison.png)

## 复现

后续在相同硬件与八块输出下加重 GEMM 和后处理，实测两种映射分别用 165,561 和 962,190 周期。[K=256、56 次 FMA 的 RTL 对照](../eight_heavy56/README.md)

普通融合在 WSL 的独立目录中用新设备进程复跑，两次端到端均为 16,588 周期。剔除含主机指针或墙钟时间的 VXDRV 提示后，两次的 6,967 条 RTL 日志记录一致，其中 6,862 条为 CORE 事件。离线从原始日志重算也复现了三张 CSV 和对照图。

从仓库根目录使用以下命令。前两条 Python 分析命令只读取归档数据即可重算，绘图需要 Matplotlib。

```bash
p=experiments/kmu_placement/rtl/factorial_eight_fused
python3 "$p/analyze.py" "$p/results"
python3 "$p/output_tiles.py" "$p/results"
python3 "$p/plot.py" "$p/results"
```

重新仿真时，先按[八块对照实验](../factorial_queue_eight/README.md)准备八块宿主、四种设备镜像和双核 DPI 观察器。新实验使用其中的 PP 镜像；下列命令在独立目录重新执行普通融合的 timing SimX 与双核 RTL，并与归档 PP 比较。

```bash
p=experiments/kmu_placement/rtl/factorial_eight_fused
out="$PWD/reproduced-eight-fused"
python3 "$p/run.py" "$out"
python3 "$p/analyze.py" "$out"
python3 "$p/output_tiles.py" "$out"
python3 "$p/plot.py" "$out"
```
