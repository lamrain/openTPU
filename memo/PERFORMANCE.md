# openTPU 性能测量

本文整理仓库中现有的性能工具，以及如何估算 MXU 理论峰值和从实板测试周期换算有效运算率。
MXU 的结构和指令细节参见 [OTPU_MXU.md](OTPU_MXU.md)。

## 1. 先区分指标

| 指标 | 含义 | 注意 |
|---|---|---|
| 理论峰值          | 假设运算阵列满负荷、连续工作的上限     | 由硬件配置和时钟推算，不是实测值 |
| 有效 GOPS        | 测试工作量除以实际用时，十亿次运算/秒   | 必须说明精度、shape、运算计数和计时范围 |
| 设备周期          | FPGA 设备执行程序的周期数            | 通常不包含主机编译和预先上传数据的时间 |
| 端到端时间        | 主机发起到结果可用的墙钟时间           | 受编译、数据复制、驱动和主机负载影响 |
| token/s、TTFT   | 具体 LLM 的生成吞吐、首 token 延迟    | 不是通用算力，受模型、上下文和采样方式影响 |
| MXU / MAC 利用率 | 采样窗口中 MXU 忙或发生 pop 的周期比例 | 不是运算次数，不能直接当作精确 GOPS |

本文件按矩阵乘的一次乘加计为 **2 OP**。有些资料按 1 MAC 计数，对比时需明确口径；
INT8、FP4 和 FP32 的运算率也不能不加说明地相互比较。

## 2. 仓库中已有的工具

目前没有发现直接输出实板 TOPS/GOPS 的通用基准，但已有以下工具：

| 工具 | 测量内容 | 执行位置和限制 |
|---|---|---|
| [`tools/rw_bench.py`](../tools/rw_bench.py#L1)       | FP4 权重流、MM 与 DMA 并行时的周期和 B/cycle     | `card` 为实板，`sim` 为 RTL 仿真；不是专门的峰值算力测试 |
| [`tools/mxu_bench.py`](../tools/mxu_bench.py#L1)     | 不同 `MCOLS` 和激活行数下的 Qwen3 MLP 周期       | Verilator RTL 仿真；全模型吞吐和 TTFT 是根据测量推算 |
| [`tools/perf_qwen.py`](../tools/perf_qwen.py#L1)     | 模型 decode 周期、roofline、DRAM 效率和 MXU 停顿 | Verilator RTL 仿真；可选 DDR 模型，并用指定频率换算 token/s |
| [`tools/bench_llm.py`](../tools/bench_llm.py#L1)     | Qwen3 prefill、decode、TTFT 和 roofline       | RTL 仿真及模型外推；默认不包含主机时间 |
| [`tools/batch_bench.py`](../tools/batch_bench.py#L1) | 不同 batch 的设备周期、墙钟时间和 token/s         | `--backend board` 为实板，`isa` 为 ISA 模拟器 |
| [`opentpu/profile.py`](../opentpu/profile.py#L1)     | RTL trace、单元利用率、DRAM 和 roofline 分析     | 主要用于分析程序瓶颈，不直接等于端到端算力 |
| [`otpu-smi`](../opentpu/host/smi.py#L1)              | 板卡时钟、MXU/MAC 利用率、带宽、停顿和进程状态      | 读取硬件计数器；`--sim` / `--fake` 不是真实板卡测量 |

[`docs/benchmarks.md`](../docs/benchmarks.md#L1) 包含历史 RTL 仿真结果，其参数与当前板卡配置可能不同，不能直接当作当前实板结果。

## 3. 用实板周期换算有效 GOPS

### 3.1 运行已有的 FP4 MM 测试

在仓库根目录，设备、驱动和兼容 bitstream 已就绪时：

```sh
otpu-smi
python3 tools/rw_bench.py card --modes mm --mb 8
```

**数据安全**：`rw_bench.py` 会向板卡 DRAM 写入测试 image 和程序；
[`Board.scrub()`](../opentpu/host/board.py#L990) 在需要 ECC 初始化时还可能
清空整片 DRAM。运行前确认设备空闲、没有需要保留的板卡数据，也不要与其他
任务并发使用该设备。

[`rw_bench.py`](../tools/rw_bench.py#L34) 默认 `H=1024`、`R=1024`，
激活 shape 为 `1 × 1024`，权重 shape 为 `1024 × 1024`，权重格式为 FP4，
激活经 QACT 量化。`--mb 8` 按代码使用的 MiB 计算，得到 `n_mm=16`：

```text
每次矩阵乘逻辑 MAC 数 = 1 × 1024 × 1024
总逻辑 OP 数 = 16 × 1 × 1024 × 1024 × 2 = 33,554,432
```

该值只计逻辑矩阵乘乘加，不包括量化、scale、bias 或其他操作；并不声称每次
乘加都对应两条实际硬件指令。`--mb` 改变后须依据代码中的 `n_mm` 重新计算，
不能继续使用该固定数字。

### 3.2 换算公式

记录测试输出的 `cycles` 和 `otpu-smi` 显示的实板核心频率 `f_MHz`：

```text
设备时间（秒） = cycles / (f_MHz × 1,000,000)
有效 GOPS      = 33,554,432 × f_MHz / (cycles × 1,000)
```

例如，**仅作为算术示例**，若时钟为 133.33 MHz、测得 100,000 周期，
则有效吞吐约为 44.74 GOPS；这不是本次的实板测量结果。
脚本打印的 `MM MB` 包含权重和 scale 数据，`B/cycle` 是数据速率，不是 GOPS。
`--mhz` 用于仿真内存时序；实板换算要使用板卡实际核心频率。

测试的设备周期覆盖程序内的加载、量化、矩阵乘和输出存储等，不只覆盖
PE 运算；测试数据写入和程序加载发生在 `board.run()` 之前，不计入该周期。
该脚本面向权重流和 DMA 竞争，激活只有一行，也没有在此测试中校验结果，
因此所得值既不是纯 MXU 峰值，也不能代替正确性测试。

## 4. 当前默认配置的理论峰值

[`targets/ypcb-00338.toml`](../targets/ypcb-00338.toml#L17) 默认 m4：
`S=1`、`D=128`、`MCOLS=4`、核心时钟 `133.33 MHz`。假设 INT8 点积的所有
PE 每周期各完成一次 MAC，一次 MAC 算 2 OP：

```text
理论 MAC/s = S × D × MCOLS × f
           = 1 × 128 × 4 × 133.33 MHz
           ≈ 68.26 GMAC/s
理论 OP/s  = 2 × MAC/s ≈ 136.53 GOPS = 0.13653 TOPS
```

这是 **INT8 MXU 点积阵列的理想上限**，不是板卡整机实测，不包含 VPU、
量化或浮点后处理；也不能称为 FP32 TFLOPS。实际构建可能使用不同的参数或
频率，须以运行中的 bitstream 为准。要接近该上限，需要足够的有效激活行、
权重带宽以及连续工作的阵列；单行测试不能假定全部 `MCOLS` 列都做有用计算。

## 5. 测量真实模型和定位瓶颈

在已安装 Qwen3 checkpoint、设备空闲且支持相应功能时，可用：

```sh
python3 tools/batch_bench.py --model qwen3 --backend board --slots 8 --context 64
```

该工具输出各场景的 `Mcyc_run`、`Mcyc_tok`、`device_ms_run`、`wall_ms_run`
和 `tok_s`，可以区分设备运行时间与主机端开销；具体可运行的 batch 和模式受
bitstream 能力、设备内存及模型约束。测试会使用板卡内存，不应与其他任务并发。

另一个终端可运行 `otpu-smi -l 1`，观察 MXU、MAC、DRAM 带宽、
`MXU-starve` 等指标；并结合 [`perf_qwen.py`](../tools/perf_qwen.py#L1) 的
RTL trace / roofline 分析瓶颈。`MAC` 计数对应 MXU `pop` 活跃周期，
不记录每周期究竟有多少有效列或元素参与计算，因此不能直接乘理论峰值当作
精确的实测算力。具体计数器见 [`otpu_mxu.sv`](../rtl/mxu/otpu_mxu.sv#L394)
和 [`board.py`](../opentpu/host/board.py#L631)。

## 6. 后续可扩展的基准

若需要稳定、可比较的算力报告，可以基于 `rw_bench.py` 增加：

1. INT8 和 FP4、多组 `M/N/K`、不同 `MCOLS` 的测试，覆盖单行和多行。
2. 自动读取实际板卡时钟，报告逻辑 MAC/OP、设备周期和有效 GOPS；
   分开报告包括主机编译和数据传输的端到端时间。
3. 预热、重复运行并报告统计结果，记录 bitstream、时钟、格式和 shape。
4. 与 ISA simulator 或量化参考结果对比，区分性能测试与数值正确性。
5. 报告 MXU 活跃、DRAM 饥饿和 TMEM 竞争等计数，帮助解释未达到峰值的原因。

开发这些功能时应注意设备互斥、DRAM 覆盖和 ECC 初始化；高利用率并不意味着
每条计算路径都按理论峰值完成有效工作。