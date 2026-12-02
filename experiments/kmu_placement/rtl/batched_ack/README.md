# 消费核逐块确认与两块合并确认

同一份 GEMM–ReLU 输入（M=64、N=128、K=16、seed=1）产生四个 64×32 的输出 tile。核 0 的四个计算 warp 每写完两块就发布该组的两个 ready，核 1 的一个 warp 逐块读取数据、执行 ReLU 并写回。中间结果存放在共享 L2 内两个各 8 KiB 的槽中。每个槽恰好被复用一次。[双核 RTL 配置](../SYSTEM.md) · [生产核成对发布基线](../batched_publish/README.md)

逐块确认时，消费者写完每个 tile 就执行释放屏障并发出该块的 ack。合并确认时，消费者逐块读取 ready 并执行获取屏障，处理完第二块后才执行本组的释放屏障，再按先后顺序写出两个独立的 ack。两个槽有各自的序号。该改动保留了消费者的四次获取屏障，将释放屏障从四次降到两次。[消费核补丁](pair_ack.patch)

## 正确性

逐块确认和成对确认均通过 SimX 与双核 RTL 的 CPU 参考校验。每次检查 8,192 个 ReLU 输出、两个槽中保留的 4,096 个原始 GEMM 值以及最终 ready/ack 序号。各次输出哈希均为 `8943531074603557669`。两个核各处理四块，512 个张量微操作均由核 0 发射。[RTL 逐块日志](results/rtl_single_ack.log) · [RTL 成对日志](results/rtl_pair_ack.log)

在采用新消费核的主实验中，每个 tile 的 64 条 SIMD 写槽指令与 64 条 SIMD 读取指令均被追踪到。生产核读到槽 0 的旧 ack 后又过 472 周期才发出首次覆写，槽 1 对应为 403 周期。每组中第二块的最后一次槽读取均发生在第一条 ack 之前。[逐槽实测](results/slot_lifetimes.csv)

## 与上一轮实现直接比较

| RTL 指标 | 逐块确认 | 成对确认 | 成对减逐块 |
| --- | ---: | ---: | ---: |
| 首个 ready 在 L2 发布 | 40,893 | 36,982 | −3,911 |
| 首个 ack 在 L2 发布 | 57,368 | 65,476 | +8,108 |
| 生产核等槽 0（MCYCLE） | 11,901 | 23,998 | +12,097 |
| 生产核等槽 1（MCYCLE） | 10,796 | 271 | −10,525 |
| 生产核等槽合计 | 22,697 | 24,269 | +1,572 |
| 消费核 fence 次数 | 8 | 6 | −2 |
| 每个 L2 bank 的扫描次数 | 45 | 39 | −6 |
| 任一 L2 bank 在扫描的周期 | 93,886 | 81,473 | −12,413 |
| 所有 L2 bank 都未扫描的周期 | 43,714 | 45,178 | +1,464 |
| **端到端周期** | **137,600** | **126,651** | **−10,949（−7.96%）** |

第一次 ack 虽推迟，成对版在生产核来取槽 1 时已经发布了第二条 ack。对槽 1 的轮询由 68 次变为 1 次。两次 `wait_seq` 合在一起只增长 1,572 周期。等待与扫描可在同一拍发生，不宜把两者的差值相加来推算总周期。[核内等待明细](results/core_ack_waits.csv) · [L2 轮询记录](results/l2_ack_waits.csv)

原实现每个 bank 的 45 次扫描中，29 次在生产核持有 fence 时开始，16 次在消费核持有 fence 时开始。成对版对应为 27 和 12。尤其值得区分的是，成对版首个 ready 已经早了 3,911 周期，这时消费者尚未发出任何 ack；在这之后到设备返回空闲，则又缩短了 7,038 周期。为检验改变代码布局对测量的影响，我们又让两种确认策略共用下文的同一份代码布局。[各次屏障](results/fence_intervals.csv) · [时长分解](results/layout_comparison.csv)

## 固定机器码布局，单独比较确认策略

两份 7,397 字节的设备镜像仅一个字节不同。它把同一消费核函数中的策略寄存器设为 0 或 1，其余指令和地址均相同。策略寄存器第一次参与决策时，消费者已经处理完首块 ReLU。两版在设备启动时刻、前两个 ready 的发布、首次读取 ready 以及第一个消费核获取屏障上均一致。在记录的事件流中，第一次出现差异的位置正是逐块版执行第一块末尾的释放屏障。[设备镜像与机器码验证](layout_control/results/layout.txt) · [共用消费核代码](layout_control/consumer.patch)

| RTL 指标 | 逐块确认 | 成对确认 | 成对减逐块 |
| --- | ---: | ---: | ---: |
| 首个 ready 发布 | 38,975 | 38,975 | 0 |
| 槽 0 的首次 ack 发布 | 55,928 | 68,106 | +12,178 |
| 槽 1 的首次 ack 发布 | 73,274 | 68,219 | −5,055 |
| 生产核等待槽 0（MCYCLE） | 12,390 | 24,600 | +12,210 |
| 生产核等待槽 1（MCYCLE） | 11,251 | 271 | −10,980 |
| **生产核等槽合计** | **23,641** | **24,871** | **+1,230** |
| 每个 L2 bank 的扫描次数 | 46 | 42 | −4 |
| 至少一个 L2 bank 在扫描的周期 | 96,044 | 87,797 | −8,247（−8.59%） |
| 所有 bank 均未扫描的周期 | 45,676 | 46,272 | +596 |
| **设备端到端周期** | **141,720** | **134,069** | **−7,651（−5.40%）** |

所有四个 bank 的生产核 fence 窗口中都各启动 30 次扫描，消费核 fence 窗口中的扫描则各从 16 次降为 12 次。按全局周期计算，消费核持有 fence 时的扫描减少 8,311 周期，生产核持有 fence 时的扫描增加 64 周期，合计减少 8,247 周期。[扫描与屏障交集](layout_control/results/comparison.csv)

该对照中，生产核都在第 43,996 周期第一次在 L2 查询槽 0 的旧 ack。槽 0 的首次轮询到第一次成功读的跨度从 11,971 增至 24,181 周期。轮到槽 1 时，逐块版又等了 10,930 周期，成对版的第一次轮询就读到了目标序号。两次 L2 轮询跨度之和从 22,901 增至 24,181 周期。[L2 轮询记录](layout_control/results/l2_ack_waits.csv) · [核内 MCYCLE](layout_control/results/core_ack_waits.csv)

因此，在此短流中，合并确认给生产核带来实际等槽代价，同时减少了消费核的释放屏障与扫描。固定机器码布局后仍获得 5.40% 的端到端收益，这个数字更适合估计确认策略本身的效果。直接修改上一轮内核得到的 7.96% 则描述两份单独编译的实现。[两组对照的启动与后续时长](results/layout_comparison.csv)

## 测量与复现

后续的[发布与确认 2×2 对照](../factorial_queue/README.md)将两项策略同时放入同一套代码布局，测量确认策略的收益是否随生产核的发布方式而改变。

- ready 和 ack 的时刻取 L2 bank 提交相应原子写的边沿。L2 扫描按至少一个 bank 在扫描的全局周期统计。端到端周期从设备启动到返回空闲，包含收尾。点积使用 DPI，指令发射、LSU、DXA、L2 和运行控制走 RTL。
- 生产核在复用槽前执行 `wait_seq`。主实验用提交端的两次 MCYCLE 读数之差分别计算两个槽的等待，核对其和等于主机读回的 `wait0`。另行记录的轮询区间从第一次发出 LSU 读到匹配序号返回。L2 层的第一次轮询即成功时，两个 L2 事件之间为零周期，该读指令在核内仍然耗时。[槽等待记录](results/core_ack_waits.csv)
- 逐块确认镜像使用上一轮的双块发布版本。本轮重新运行其 RTL 时钟与原子事件，并与归档逐项匹配。另一次采集的 LSU 记录含每条 SIMD 访问的 lane 0 地址和指令地址，可用反汇编识别实际的槽写入与消费读取。[数据访问](results/slot_lifetimes.csv)

只需归档日志和 Python 3.10 以上版本，即可在仓库根目录重新生成统计。

```bash
p=experiments/kmu_placement/rtl/batched_ack
python3 "$p/analyze.py" "$p/results"
python3 "$p/verify_reuse.py" "$p/results"
python3 "$p/analyze.py" "$p/layout_control/results" --matched-layout
python3 "$p/verify_reuse.py" "$p/layout_control/results" --single-trace "$p/layout_control/results/core_single_ack.log.gz"
python3 "$p/compare_layouts.py" "$p/results" "$p/layout_control/results"
```

从头重新采集主实验需先按[系统构建说明](../SYSTEM.md)准备 WSL/Linux 环境。下列命令使用新的结果目录。逐块确认 LSU 对照默认使用归档；也可运行 `core_trace.py single_ack "$out"` 重新采集，向最后一条命令传入 `--single-trace "$out/core_single_ack.log.gz"`。

```bash
p=experiments/kmu_placement/rtl/batched_ack
out="$PWD/reproduced-batched-ack"
bash "$p/../batched_publish/build.sh" "$out/producer"
bash "$p/build.sh" "$out"
python3 "$p/run_simx.py" "$out"
python3 "$p/../batched_publish/run_rtl.py" prepare
python3 "$p/replay_rtl.py" single_ack "$out"
python3 "$p/replay_rtl.py" pair_ack "$out"
python3 "$p/../batched_publish/check_runs.py" prepare-lsu
python3 "$p/core_trace.py" single_ack "$out" --instructions-only
python3 "$p/core_trace.py" pair_ack "$out"
python3 "$p/analyze.py" "$out"
python3 "$p/verify_reuse.py" "$out"
```

在相同的 WSL 环境中，可继续生成两份布局相同的镜像并重跑两种确认策略。控制组构建脚本同时校验机器码差异并执行两次 SimX 数值检查。

```bash
layout="$out/layout"
bash "$p/layout_control/build.sh" "$layout"
for policy in single_ack pair_ack; do
    python3 "$p/replay_rtl.py" "$policy" "$layout" --layout-control
    python3 "$p/core_trace.py" "$policy" "$layout" --matched-layout
done
python3 "$p/analyze.py" "$layout" --matched-layout
python3 "$p/verify_reuse.py" "$layout" --single-trace "$layout/core_single_ack.log.gz"
python3 "$p/compare_layouts.py" "$out" "$layout"
```
