# 双核 GEMM–ReLU：按 tile 平分与按算子分工

在本次 Vortex v3.0 SimX 配置和两个矩阵形状下，两个核平分 tile、各自融合 GEMM–ReLU 的吞吐最高。固定 M=256、N=128 时，K=64 比一核 GEMM、一核 ReLU 快 2.29 倍，K=256 快 1.90 倍。

## 队列复测与硬件配置

上游提交 `7fe19369587c087f902c3e2bc2add612aa910a95`，RV32，toolchain v3.0.1。1 个 cluster、2 个核，每核 8 warp、32 lane、issue width 4、4 个 TCU block。启用 DXA、TCU、WGMMA、原子操作和共享 L2，关闭私有 D-cache 和 L3。相较上一轮队列配置，issue width 也从 1 调到 4，以运行已有的四 warp WGMMA 内核。队列和矩阵实验使用相同的有效硬件配置。

先运行原有 32-lane 生产者和消费者，传递 8 KiB tile，深度 2。两个种子均完成 32 轮，核号分别为 0 和 1。逐字内容、每个 lane 的覆盖数量、逐轮校验和以及最终槽序号均正确。首轮为 19,740 cycles，后 24 轮平均为 10,738.625 cycles/tile，上轮为 10,527.417。该差异反映整套配置的变化。微基准包含生成和逐字校验成本，因此下面的 GEMM 周期单独实测。

## 映射与计时

每个工作负载有 16 个 64×32 输出 tile，FP16 输入、FP32 累加与输出。三种映射使用同一设备二进制，同一组 DXA 描述符、输入双缓冲、K 方向预取和 WGMMA 微内核。核号由设备端记录。计时取单次 kernel 启动前与完成后的 SimX MCYCLE 差。SimX 在每个 core tick 无条件推进 MCYCLE，两核差值一致。数据上传、下载和 CPU 参考计算都在计时区间之外。

| 映射 | core 0 | core 1 | K=64 cycles | K=256 cycles |
|---|---|---|---:|---:|
| 双核平分，核内融合 | 偶数 tile，GEMM 后直接在寄存器中 ReLU | 奇数 tile，做相同工作 | 55,248 | 168,770 |
| 双核分工，双槽交接 | 全部 16 个 tile 的 GEMM，输出原始 FP32 到槽 | 一个 warp 逐 tile 读取、ReLU、写回 | 126,284 | 321,151 |
| 单 CTA 融合对照 | 一个 CTA 完成全部 16 个 tile | 空闲 | 100,985 | 319,495 |

平分和分工各发出两个四 warp CTA，沿用现有 KMU 分配，一核一个 CTA。分工方式下，消费者只有一个活跃工作 warp，其余三个直接退出。生产核用四个计算 warp 写完 tile，经过 fence 和 CTA barrier 后由 leader 发布 ready；消费者读出并写完后再发布 ack。每个槽独立使用带代际序号的原子标志。每个中间 tile 在全局地址空间经共享 L2 路径写入、读出各 8 KiB。这是逻辑数据量，实际 DRAM 传输量未在本轮测量。

## 为什么融合更快

- **K=64**：从单 CTA 融合改成两个核分摊，吞吐提升 1.83 倍。若第二核只做 ReLU，整体反而比单 CTA 融合多用 25,299 cycles（25.05%）。生产者 leader 的槽复用等待累计 20,812 cycles，说明交接端出现了可观的等待。该计数包括轮询指令和计时开销，其他 warp 或另一个核可能同时工作。
- **K=256**：从单 CTA 融合改成两个核分摊，吞吐提升 1.89 倍。分工比单 CTA 融合仅多用 1,656 cycles（0.52%），却比双核融合多用 152,381 cycles。ReLU 核的 ready 轮询累计 204,420 cycles，约占全程 63.7%；生产者等待槽复用仅 2,998 cycles。此时占主导的是把 GEMM 集中在一个核后损失的并行度。
- 每组执行的 TCU 指令计数总量相同。K=64 时，平分为 4,096 + 4,096，分工为 8,192 + 0；K=256 时分别为 16,384 + 16,384 和 32,768 + 0。

## 校验与复现

每种映射和 K 各用两个不同种子，并对 seed 1 再独立启动一次，共 18 次 GEMM 运行，另有 2 次队列运行。每次检查全部 32,768 个输出，数据包含正、负和精确为零的累加结果。分工模式还检查最后两个槽中全部 4,096 个激活前的 FP32 值和最终序号。全部通过；相同输入下三种映射的输出哈希一致，重复启动的周期、TCU 计数和等待计数一致。适用范围为这两个 K、固定 tile 和当前一核一 CTA 映射。

在已部署该仓库固定版本和工具链的 WSL/Linux 环境中，从本实验目录运行：

```bash
bash run.sh queue /tmp/project20-spatial
bash run.sh gemm /tmp/project20-spatial
python3 summarize.py /tmp/project20-spatial
```

使用 `python3 summarize.py results` 可直接按归档日志重建比较表。[全部 GEMM 测量](results/measurements.csv) · [队列复测 1](results/queue_s1.log) · [队列复测 2](results/queue_s2026.log) · [设备端实现](spatial_gemm/kernel.cpp)
