# 双核 RTL 长流水：从 8 个输出 tile 到 128 个

本实验检验把输入加长能否摊薄跨核流水线的启动和排空，以及 timing SimX 上观察到的性能交点能否在 RTL 复现。固定 K=256、N=128、FP16 输入、FP32 累加，每个输出先做 ReLU，再做 56 次相互依赖的 FP32 FMA。每个 tile 有 64 × 32 个元素，增加 M 来延长流水。每个长度、每种映射都是一次独立启动。

**26 组正式 RTL 运行和对应的 26 组 timing SimX 运行均已通过校验。** 原逐块程序在 SimX 的 96 和 128 块领先点，在 RTL 都由普通融合领先。成对交接程序在 RTL 的六个规模中都是 4 个后处理 warp 优于 8 个，普通融合又优于两种跨核分工。正式 RTL 的设备周期取启动至空闲，包含最后排空。[原程序复测](legacy/README.md) · [成对交接的原始 RTL 日志](results/rtl)

![成对交接的每块 RTL 周期，以及逐块原程序在 SimX 和 RTL 上的跨核与融合耗时比](results/long_stream.png)

## 直接复测原 SimX 交点

| 输出 tile 数 | SimX 普通融合 | SimX 逐块跨核 | RTL 普通融合 | RTL 逐块跨核 |
| ---: | ---: | ---: | ---: | ---: |
| 64 | 1,270,000 | 1,279,183 | 1,286,040 | 9,275,402 |
| 92 | 1,825,839 | 1,829,582 | 1,844,516 | 13,106,941 |
| 96 | 1,911,586 | **1,905,265** | **1,931,573** | 13,899,960 |
| 128 | 2,555,415 | **2,531,015** | **2,574,889** | 18,524,524 |

用原设备镜像和原输入，SimX 在 96、128 块时分别给出 0.33% 和 0.95% 的跨核周期节省；RTL 上的跨核耗时分别为同组普通融合的 7.20 和 7.19 倍。128 块时 RTL 普通融合在 2,574,889 周期内完成，跨核的**非扫描**周期也只有 2,594,703，但还经历了 **15,929,821** 周期的 L2 扫描，占 15,949,635 周期端到端差额的 99.88%。扫描窗口是观测到的缓存状态；修改屏障时序后可节省多少周期，需要另行测量。[同镜像交叉验证](legacy/results/comparison.csv) · [扫描、首块与排空](legacy/results/metrics.csv)

## 成对交接的 RTL 长度扫描

| 输出 tile 数 | 两核普通融合 | 跨核，4 个后处理 warp | 跨核，8 个后处理 warp |
| ---: | ---: | ---: | ---: |
| 8 | 165,446 | 628,183 | 927,204 |
| 16 | 323,848 | 1,215,045 | 1,836,510 |
| 32 | 639,714 | 2,406,494 | 3,652,908 |
| 64 | 1,285,826 | 4,788,182 | 7,285,979 |
| 96 | 1,931,346 | 7,170,565 | 10,919,320 |
| 128 | 2,574,761 | 9,552,147 | 14,552,219 |

六个长度都由普通融合领先。4 个后处理 warp 是测过的两种跨核分工中较快的一种。从 8 块增到 128 块，它相对融合的耗时比仅从 3.80 降到 3.71。[18 组独立启动](results/summary.csv) · [对照表](results/comparison.csv)

| 128 tile 的时间分解（RTL 周期） | 普通融合 | 跨核 4 warp | 跨核 8 warp |
| --- | ---: | ---: | ---: |
| 启动至首个完整 tile 发出最后一条输出写请求 | 45,238 | 110,364 | 146,492 |
| 流水中段每输出一个 tile | 20,072 | 74,400 | 113,483 |
| 最后一条输出写请求至设备空闲 | 951 | 23,496 | 11,001 |
| 96 → 128 两次独立启动，每新增一块的周期 | 20,107 | 74,424 | 113,528 |
| 至少一个 L2 bank 在扫描的总周期 | 0 | 5,265,733 | 10,550,208 |

增加流长确实摊薄了一部分固定成本，但处理每一块的速度决定了最后的胜负。4-warp 跨核方案从 16 到 128 块的五个规模，收尾都是 23,496 周期；单从 96 增至 128，跨核就比融合多花了 1,738,167 周期。按每块的输出写请求算出的中段速度与两个独立规模之差吻合。8-warp 的收尾更短，但它每块触发的同步开销更高。按 128 块整次运行，扫描周期约为 4-warp 的两倍。[长度增量](results/marginal.csv) · [逐块进度](results/tile_progress.csv) · [逐对进度](results/pair_progress.csv)

同一份成对交接机器码在 timing SimX 上的六个规模也都由融合领先。128 块时普通融合、跨核 4 warp、跨核 8 warp 分别用 2,557,293、3,950,101 和 3,746,122 周期；两种后端对 4 和 8 个消费 warp 的快慢排序相反。[同镜像 SimX 记录](results/simx_summary.csv)

## 两份程序各自回答什么问题

- **成对发布和确认的程序**沿用八块实验的设备机器码，只让宿主接受不同的 M。普通融合让两核按奇偶编号各算一半 tile，并在寄存器中做后处理。跨核方案让核 0 做全部 GEMM，核 1 用 4 个或 8 个 warp 做全部后处理，两个 8 KiB 槽通过共享 L2 交接。三种配置使用同一份设备镜像，测 8、16、32、64、96、128 个 tile。[八块对照](../eight_heavy56_w2/README.md)
- **原来在 SimX 出现交点的程序**保留逐块同步、8 个后处理 warp 的原机器码、seed 1 的原输入序列、原融合入口和矩阵尺寸。只改宿主，把输出的设备地址和长度提供给观察器。在各自的程序版本内部比较两种映射，可以区分更换模拟后端的影响和更换程序的影响。[原始门槛实验](../../../unified_evaluation/tile_stream/dense/RESULTS.md)

## 测量范围

RTL 采用 Vortex 两核模型，每核 8 个硬件 warp，每 warp 32 lane，4 路发射，启用 DXA、TCU 和共享 L2，旁路私有 D-cache。KMU 放置、发射、操作数、屏障、LSU 和缓存运行在 Verilated RTL 中，标量浮点运算和张量点积使用 Vortex 的 DPI 后端。[模型配置](../SYSTEM.md)

- **端到端周期**从设备 launch 边沿量到设备返回空闲，包括启动和收尾，排除主机数据准备和结果读回。SimX 使用各自程序已有的计时器，两个后端分别对普通融合计算耗时比。
- **中段每 tile 周期**取按输出进度排序的第 2 个至倒数第 3 个 tile 的最后一条输出写请求之间的周期，除以两端之间新增的 tile 数。从不同独立长度的总耗时作差，还能得到多处理一块的边际成本。
- **收尾周期**从最后一块发出最后一条输出写请求量到设备空闲。**L2 扫描周期**统计端到端窗口内至少一个 bank 在扫描的周期，四个 bank 同拍扫描只记一次。扫描可与核上其他工作重叠。
- 每个输出与 CPU 参考逐元素比对。成对交接程序还用独立的 Python 数值参考校验各规模的输出哈希，检查两核实际放置、TCU 指令分布、最终两个槽和 ready/ack 序号。逐 tile 记录须包含 64 条指向最终输出的 SIMD 写请求，且全部来自预期的核。

## 复现

先按[八块设备镜像构建说明](../eight_heavy56_w4/README.md)准备 Vortex v3.0 WSL/Linux 环境。复测原逐块程序还需要[历史 dense 实验](../../../unified_evaluation/tile_stream/dense/RESULTS.md)生成的设备镜像和宿主源文件。以下命令从项目仓库根目录运行，`--jobs` 控制同时运行的独立进程数量。

```bash
p=experiments/kmu_placement/rtl/long_heavy56
out="$PWD/reproduced-long-heavy56"
bash "$p/build_host.sh" "$out"
python3 "$p/prepare_model.py"
python3 "$p/build_fast.py" --jobs 4
python3 "$p/run_simx.py" "$out" --jobs 3
python3 "$p/run_rtl.py" "$out/rtl" --observer long-observer-O1 --jobs 3
python3 "$p/analyze.py" "$out" --rtl-dir "$out/rtl"

bash "$p/legacy/build_host.sh" "$out/legacy"
python3 "$p/legacy/check_simx.py" --out "$out/legacy" --jobs 3
model="${PROJECT20_WORK_ROOT:-$HOME/cs254a/project20}/kmu-placement-rtl/vortex/build32-rtl-placement-dpi"
python3 "$p/legacy/run.py" --out "$out/legacy" --observer "$model/long-observer-O1" --jobs 3
python3 "$p/legacy/analyze.py" --out "$out/legacy"
python3 "$p/plot.py" --paired "$out" --original "$out/legacy"
```

只用归档日志核对结果无需 WSL 或 Verilator。在仓库根目录运行以下命令，前两条仅需 Python 标准库，绘图需要 Matplotlib。

```bash
p=experiments/kmu_placement/rtl/long_heavy56
python3 "$p/analyze.py" "$p/results" --rtl-dir "$p/results/rtl"
python3 "$p/legacy/analyze.py" --out "$p/legacy/results" --rtl-dir "$p/legacy/results/rtl"
python3 "$p/plot.py"
```
