# 四轮空载双槽队列的周期归因

深度为 2 的 L2 队列在同一设备镜像上运行四轮。核 0 发布，核 1 消费，每轮载荷为 0 个字。两个核心分别完成了 4 次发布和 4 次确认，数据、覆盖、代际序号和超时计数全部通过。主机报告与上一轮基线逐项相同。硬件采用两核、每核 8 warp、每 warp 32 lane、共享 L2、旁路私有数据缓存的配置。这个微基准只执行整数与同步指令。[基线用例](../results/queue_control/README.md)

## 48,100 个周期花在哪里

消费者在第一轮后读两次计数器。基线报告的跨度从**第二次**读取开始，到第四轮完成后的读取为止。对应指令地址为 `0x80000640` 和 `0x80000664`。RTL 中两条指令的提交时刻为 29,990 和 78,090，返回的 MCYCLE 为 29,927 和 78,027，两种差值都为 48,100。SimX 读取时刻为 4,740 和 10,192。下表按半开区间统计，同一个周期中多个核锁住或多个 bank 同时扫描，各只计一次。[时钟锚点](results/rtl_core_mcycle.csv) · [区间统计](results/fence_window.csv)

| 互斥的周期类别 | SimX | RTL | RTL 多出的周期 |
| --- | ---: | ---: | ---: |
| 至少一核的 LSU 等待 fence，且至少一个 L2 bank 在扫描 | 0 | 41,548 | 41,548 |
| 至少一核的 LSU 等待 fence，所有 bank 都未扫描 | 8 | 449 | 441 |
| 两核均未锁住，至少一个 L2 bank 在扫描 | 0 | 0 | 0 |
| 两核均未锁住，所有 bank 都未扫描 | 5,444 | 6,103 | 659 |
| **总计** | **5,452** | **48,100** | **42,648** |

两种模型在 fence 窗口中的差额为 41,989 周期，占总差额的 98.45%。RTL 生产核、消费核分别锁住 8,275 和 37,811 周期，其中 4,089 周期同时锁住。这里测的是当前实现中周期的归属。改动 fence 后调度和两核重叠也会变化，实际可节省的周期需要单独测量。

RTL 的 `VX_lsu_slice` 在 fence 请求上设置 `is_flush`，并保持 `fence_lock` 直到收到对应响应。`VX_cache_init` 启动缓存刷新，各 bank 的 `VX_cache_flush` 进入 `STATE_FLUSH`，扫描缓存行及写回方式下的各个 way。观察器直接读取四个 bank 的状态。SimX 的 `LsuUnit` 等待本核 LSU block 的挂起请求排空并取得输出通路，这个用例的测量窗口内未进入 L2 的 `processFlush`。同一观察器在测量窗口结束后记录到了四个 SimX bank 的刷新。[RTL 状态变化](results/rtl_flush.log) · [SimX 观测说明](simx.md)

## 每一轮如何交接

下表使用 RTL 的全局模拟时钟。发布取生产核 LSU 接受 `AMOSWAP` 的边沿。L2 提交取 bank 接受原子读改写、锁存旧值和操作数的边沿。核读回取成功的 `AMOADD(+0)` 将目标代际值提交到本核的时刻。两个槽交替使用，生产者在第 3、4 轮分别读回第 1、2 轮的 `ack`，以便复用槽。第 3、4 轮的 `ack` 最终由主机校验。[两种模型逐轮对照](results/round_comparison.csv) · [RTL 指令及 L2 匹配方法](rtl_core.md)

| 轮 | 槽 | 生产核发 ready | L2 提交 ready | 消费核读到 ready | 消费核发 ack | L2 提交 ack | 生产核读到该 ack |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0 | 11,428 | 11,441 | 11,593 | 25,196 | 25,237 | 30,910 |
| 2 | 1 | 29,733 | 29,788 | 30,907 | 44,389 | 44,430 | 44,866 |
| 3 | 0 | 35,662 | 35,717 | 49,622 | 63,130 | 63,171 | — |
| 4 | 1 | 49,686 | 49,741 | 64,267 | 77,707 | 77,748 | — |

在 RTL 中，从消费核读到 ready 到发出 ack，每轮用 13,440–13,603 周期，其中消费核自身的两段 fence 覆盖 12,586–12,614 周期。在 SimX 中，以同样的核提交口径计，这段用 782–901 周期，两次 fence 合计每轮 2 周期。即使不传载荷，消费核仍要写校验记录并执行同步。[逐轮区间](results/round_comparison.csv)

第 3 轮尤其能区分「数据已发布」和「消费者已来得及读」。L2 在 35,717 提交 ready，当时消费者还在处理第 2 轮。消费者真正发出成功的轮询是在 49,570，L2 在 49,611 处理该读，核在 49,622 收到目标值。这次读请求本身占 52 周期。准备该轮询时，消费者的一次普通栈读取用了 4,116 周期，其中 4,095 周期与生产核的 fence 重叠。观测可以定位这一等待区间，单独改变缓存或 fence 策略才能量出它的因果代价。[长指令间隔](results/rtl_core_long_gaps.csv)

## 复现

从项目仓库根目录运行以下命令，即可仅用归档日志重算两个表。比较程序核对独立 RTL 观察器的全部 25 个 L2 原子事件，包括时钟、bank、操作和操作数，再合并两个时钟轴。

```bash
q=experiments/kmu_placement/rtl/queue_trace
python3 "$q/simx_decode.py" "$q/results"
python3 "$q/rtl_core_decode.py"
python3 "$q/compare_windows.py" "$q/results"
```

重新仿真需先准备上一轮的双核模型和四轮镜像。从实验仓库副本运行下列命令可重新生成本目录的原始日志。RTL 观察器复用已生成的 Verilator 对象，SimX 观察器使用独立的仿真库。两种模型均执行 SHA-256 为 `316a9419bce61300bc78c0d6eea84ea86b57cfadc284b88d1a7f13d9aeb32e5f` 的设备镜像。[双核模型准备](../SYSTEM.md) · [四轮镜像准备](../results/queue_control/README.md)

```bash
python3 "$q/simx_trace.py" "$q/results"
bash "$q/rtl_l2_run.sh" "$q/results"
python3 "$q/rtl_l2_decode.py" "$q/results/rtl_l2_run.log" > "$q/results/rtl_l2_rounds.csv"
python3 "$q/rtl_core_trace.py"
python3 "$q/rtl_flush.py" "$q/results"
```

重新仿真后，再运行上方三条分析命令。这次测量覆盖四轮空载队列；带实际 payload 的交接和 GEMM–ReLU 需要各自的时间线。
