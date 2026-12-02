# SimX KMU 的两阶段 CTA 放置

在 Vortex v3.0 的独立 SimX 构建中，主机可以按一次 kernel launch 指定 GEMM CTA 和 ReLU CTA 的目标核。两种核号顺序均通过设备端核号、每核 TCU 指令计数和 CPU 数值对照。使用的 `kernel.vxbin` 与上一轮双核实验逐字节相同（SHA-256 为 `e2e0c3669a4fb422917f6dca3cbae9738348fcaabd6f222c767256ee1a9db72f`）。

## 控制接口

设备 kernel 的 block 0 始终做 GEMM，block 1 始终做 ReLU。主机实验程序接受 `default`、`0,1` 或 `1,0`，两个数字依次表示 GEMM 核和 ReLU 核。多个参数表示在同一设备、同一已加载模块上依次运行。每轮重置输出和队列内容，性能计数取相邻启动前后的差值。

主机通过现有 CP 批量命令接口依次发出 DCR 写入和 kernel launch。新增 SimX 寄存器 `VX_DCR_KMU_CTA_PAIR` 位于 `0x024`，低、高 16 位分别保存 block 0、1 的目标 core ID 加一。KMU 在 start 时取走待用值并清空，在派发时使用目标核原有的通道就绪条件和 credit 检查。目标核暂时不可接收时，CTA 等待该核。未设置时沿用原轮转规则。

此接口支持一维两 CTA、无多 CTA cluster 的 launch，两个目标核必须不同。其他网格、无有效映射或不合法的原始寄存器值使用默认调度。实验主机入口会拒绝不支持的参数。本次验证的实现层为 SimX。上游固定提交为 `7fe19369587c087f902c3e2bc2add612aa910a95`。

## 放置与计算结果

矩阵为 M=256、N=128、K∈{64,256}。每个 split launch 有 16 个 64×32 tile，保留前轮 FP16 输入、FP32 累加与输出、DXA、TCU、共享 L2、双槽和关闭私有 D-cache 的配置。表中 TCU 计数按**物理 core 0 / core 1** 排列，核号来自各 CTA 内实际执行的 `vx_core_id()`。

| 请求 | 实际 GEMM 核 | 实际 ReLU 核 | K=64 TCU 计数 | K=256 TCU 计数 |
|---|---:|---:|---:|---:|
| 显式 0,1 | 0 | 1 | 8,192 / 0 | 32,768 / 0 |
| 显式 1,0 | 1 | 0 | 0 / 8,192 | 0 / 32,768 |
| 交换后下一轮 default | 0 | 1 | 8,192 / 0 | 32,768 / 0 |

对每个 K 和 seed（1、2026），在同一进程中连续执行 default → 0,1 → 1,0 → default → 1,0。共 20 次 split 启动。每次均检查两个阶段各完成 16 个 tile、全部 32,768 个 ReLU 输出、最后两个槽内的 4,096 个原始 GEMM 值、ready/ack 序号。所有错误计数为 0，各 K/seed 的输出哈希与原始基线相同。另跑两次默认的双核融合对照；从新进程第一次默认启动得到的 split 和融合周期均复现前轮对应记录。连续启动的周期见 CSV，本实验用来验证核放置及正确性。

## 复现

在已经构建过项目固定版 Vortex 的 WSL/Linux 中，从本目录运行。脚本创建独立的 `$PROJECT20_WORK_ROOT/kmu-placement-v3/vortex` 源码和构建目录。默认工作根为 `$HOME/cs254a/project20`。

```bash
bash run.sh /tmp/project20-kmu
python3 verify.py results
```

第一条命令构建、运行并核对新结果；第二条单独核对本目录归档的数据。构建完成后，可直接选择核号并按给定顺序连续启动，例如：

```bash
work=${PROJECT20_WORK_ROOT:-$HOME/cs254a/project20}
build="$work/kmu-placement-v3/vortex/build32-spatial-gemm"
cd "$build/tests/regression/spatial_gemm"
LD_LIBRARY_PATH="$build/sw/runtime" VORTEX_DRIVER=simx ./spatial_gemm split 64 1 1,0 default
```

[KMU 修改](kmu.patch) · [主机放置和校验修改](spatial_host.patch) · [22 次逐轮结果](results/measurements.csv)
