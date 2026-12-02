# 四个 GEMM–ReLU tile 的双核交接

实验比较两种在 Vortex 上执行相同计算的方式。普通融合把四个输出 tile 平分给两个核，每个核自行做完 GEMM 和 ReLU。跨核流水线把 GEMM 固定在核 0，把 ReLU 固定在核 1。核 0 把 FP32 中间结果写入共享 L2 的两个交替使用的槽，发布 `ready`；核 1 看到对应序号后读取结果，做 ReLU 并写回，最后发布 `ack` 允许槽复用。

两种映射使用同一个设备二进制和相同输入。M=64、N=128、K=16，随机种子为 1，一个 64×32 的中间结果占 8 KiB。每个核有 8 个硬件 warp、每 warp 32 个线程，开启 DXA、TCU 和共享 L2，关闭私有数据缓存。跨核方案使用 4 个 GEMM warp 和 1 个 ReLU warp。两核 RTL 模型以 DPI 计算点积，指令发射、操作数供给、LSU、KMU 和缓存均走 RTL。[配置与正确性检查](../SYSTEM.md) · [kernel](../../../spatial_gemm/spatial_gemm/kernel.cpp)

## 测量口径

- 端到端周期从设备开始执行 kernel 到设备返回空闲，包含启动和收尾。主机写入输入和校验结果在这个区间之外。每核 busy 周期另行记录。
- fence 周期表示至少一个核的 LSU 正等待内存屏障结束。扫描周期表示至少一个 L2 bank 处于逐行扫描状态。两个计数可以覆盖同一拍。
- tile 从 0 编号。消费者窗口从 L2 上第一次读到本 tile 的 `ready` 序号，到 L2 上提交对应 `ack`。它包括读中间结果、执行 ReLU、写输出和执行屏障。每个 GEMM tile 有 128 个实际进入点积计算的微操作。比较不同模型时按微操作接受事件计数。在 RTL 内还可以逐拍判断五级点积管线是否有有效数据。[RTL 屏障观察器](rtl_fence.md) · [RTL 点积观察器](rtl_tcu.md) · [SimX 观察器](simx.md)

## 同一个 kernel 在两种映射下花了多久

| 模型 | 映射 | 设备端到端周期 | 至少一核等 fence | 至少一个 L2 bank 扫描 | 有点积微操作获接受的周期 |
| --- | --- | ---: | ---: | ---: | ---: |
| SimX | 双核平分 tile，普通融合 | 10,448 | 0 | 0 | 249 |
| SimX | 核 0 做 GEMM，核 1 做 ReLU | 34,934 | 24 | 0 | 205 |
| 双核 RTL | 双核平分 tile，普通融合 | 10,859 | 0 | 0 | 222 |
| 双核 RTL | 核 0 做 GEMM，核 1 做 ReLU | 203,388 | 167,313 | 162,731 | 320 |

四组均完成 512 个点积微操作，8,192 个 FP32 输出通过 CPU 逐元素校验，输出哈希均为 `8943531074603557669`。两次跨核运行还通过了中间数据、两槽复用和最终 ready/ack 检查。三个独立的 RTL 观察器记录到相同的 155 个 L2 原子事务，逐项核对了时钟、地址、操作和数值。SimX 观察器与原始库的主机日志逐字节相同。[映射汇总](results/mapping_comparison.csv) · [L2 事务](results/rtl_queue_transactions.csv)

普通融合在两个模型上相差 411 周期。改用跨核队列后，RTL 比 SimX 多用 168,454 周期。把这段差额按各自运行中“至少一核等 fence”或“两核都没有等 fence”分开，前者相差 167,289 周期，占总差额的 99.31%，后者相差 1,165 周期。这个分解定位了模型在哪些状态下给出不同的时间估计。改动交接方式后，另一个核的发射和等待也会改变，收益要用改动后的端到端时间衡量。[屏障与缓存状态](results/rtl_fence_windows.csv) · [SimX 对照](results/simx_summary.csv)

在跨核 RTL 中，四个 tile 各由四个计算 warp 写入。每个写入者都执行一次 fence，再经过 CTA 屏障，由一个线程发布 ready。生产核共发生 16 段 fence，合计 133,207 周期。消费核每个 tile 执行两次 fence，合计 34,120 周期。两个核同时持有 fence 的时间只有 14 周期。162,731 个 L2 扫描周期都落在至少一核等待 fence 的窗口中，占整次运行的 80.01%。仅准备第一次发布，四个生产 warp 的 fence 就累计 34,146 周期，而普通融合完成全部四块只需 10,859 周期。[各 tile 的 fence 起止时刻](results/rtl_fence_intervals.csv)

## 实际重叠了多少

| 正在消费的 tile | RTL 首次读到 ready 至提交 ack（周期） | 此时生产核实际在算 | RTL 点积管线有有效数据的周期 | 其中消费核也等 fence 的周期 |
| --- | ---: | --- | ---: | ---: |
| 0 | 46,128 | GEMM tile 1 和 2 | 199 + 202 | 199 |
| 1 | 49,782 | GEMM tile 3 | 199 | 0 |
| 2 | 49,952 | 所有 tile 的点积已完成 | 0 | 0 |
| 3 | 16,041 | 所有 tile 的点积已完成 | 0 | 0 |

两种模型中均有 384/512 个 GEMM 微操作在消费者处理较早的 tile 时发射。其中 128 个属于紧邻的下一块，256 个属于再下一块。代码先算 GEMM，再等待旧槽的 ack，因而即使两个槽已占用，生产核仍能先把下一块的点积算到寄存器里。[RTL 逐 tile 交集](results/rtl_mapping_overlap.csv) · [SimX 逐 tile 交集](results/simx_overlap.csv)

RTL 的点积管线整次运行共有 665 个有效周期，其中 600 个落在消费者窗口。与消费核 fence 和 L2 扫描同时发生的只有 199 周期，全部来自 GEMM tile 1。即使有四分之三的点积微操作藏进了消费者窗口，算术与屏障的重叠仍只覆盖 167,313 个 fence 周期的 0.12%。这解释了为什么流水线确实启动了，两核平分 tile 却仍快得多。这个结果针对 K=16、四块、单个 ReLU warp；K=256 和更重后处理的 SimX 交叉点还需要相应的 RTL 测量。[逐周期点积活动](results/rtl_tcu_activity.csv) · [ReLU 指令与交接时刻](results/rtl_tile_handoffs.csv)

![双核交接时间线](results/split_timeline.png)

两幅图分别从各自的设备启动时刻计时，横轴每单位为一千周期，范围不同。蓝色菱形是各 tile 点积首次发射的位置，橙色是等待 fence 的区间，紫色是 L2 扫描区间。

## 后续实验

下一组实验保留双槽和逐块消费的协议，将生产核改为每写完两块才执行一组 fence，再依次发布两个 ready。两版的首次 ready、L2 扫描周期、端到端时间和复用检查见[双块发布实验](../batched_publish/README.md)。

## 复现

仅用已保存的日志即可重新生成全部统计。在仓库根目录使用 Python 3.10 或更新版本运行以下命令，最后的绘图需要 Matplotlib。

```bash
p=experiments/kmu_placement/rtl/gemm_trace
python3 "$p/simx_decode.py" "$p/results"
python3 "$p/rtl_fence_decode.py" "$p/results"
python3 "$p/rtl_tcu_decode.py" "$p/results"
python3 "$p/core_overlap.py" "$p/results"
python3 "$p/compare.py" "$p/results"
python3 "$p/plot_timeline.py" "$p/results"
```

从头重跑时，先依照[双核模型与应用构建步骤](../SYSTEM.md)准备 WSL 工程。下面的命令把新观测写入单独目录。将上面解码命令的第二个参数由 `"$p/results"` 换成 `"$out"` 即可分析重跑结果。

```bash
p=experiments/kmu_placement/rtl/gemm_trace
out="$PWD/gemm-trace-rerun"
python3 "$p/simx_gemm.py" "$out"
python3 "$p/rtl_fence_trace.py" "$out"
python3 "$p/rtl_tcu_trace.py" "$out"
python3 "$p/core_run.py" prepare
python3 "$p/core_run.py" fused "$out"
python3 "$p/core_run.py" split "$out"
```
