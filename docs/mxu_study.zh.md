# MXU 研究：板卡的位宽（MCOLS）与点积实现

> 说明：本文是 [`mxu_study.md`](mxu_study.md) 的中文译本，内容对应原文写作时点（2026-09）。
> 当前 RTL 中 `MXU_IMPL` 只保留 2（脉动阵列），`IMPL` 0/1 已被替代，详见
> [`mxu_systolic.md`](mxu_systolic.md) 与 [`mx_mxu.md`](mx_mxu.md)。

问题：YPCB-00338 构建（xc7k480t，XDMA + 2 × MIG，100 MHz）应当采用哪种 MXU？前提是
prefill 和批量 decode 可以在 MXU 的各列之间共享权重流，而单流 decode 受限于 DRAM 带宽。

## MXU 是什么

它是一台**广播权重**式引擎，不是脉动阵列：每个周期把一个 D = 128 字节的 int8 权重块广播到
MCOLS 列，每列持有一行静止的激活（ACT RAM）；每列精确归约 128 个 int8 × int8 乘积
（加法树，4 级寄存器），转换成 fp32，再乘以权重和激活的块 scale。MCOLS 就是共享一次权重
遍历的激活行数（decode 序列数或 prefill token 数）。

`otpu_mxu` 现在带有 `IMPL`（0 = 加法树，默认；1 = DSP 级联）和 `CL`（级联链长度），
以 `MXU_IMPL` / `MXU_CL` 的形式贯穿 slice、top、board 和 testbench，并可在仿真中用
`OTPU_MXU=cascade [OTPU_MXU_CL=16]` 选择。MCOLS 现在可以超过 LANES（ASCALE 的 alpha 加载
和 RMAX 回写每次只处理 LANES 个 lane；drain 本来每行就要花多个周期）。

### 级联（脉动风格）变体，IMPL=1

128 个位置组成 D/CL 条长度为 CL 的链（默认 16）。链中第 k 个位置的权重和激活字节延迟 k 个
周期（SRL 移位寄存器；权重的 skew 由所有列共享），因此每个周期都能进入一个新的块，且每一级
恰好对应 DSP48E1 的 `M` 寄存器后接 `P = PCIN + M`：一个乘积用一个 DSP，累加和走专用级联链，
不占用 fabric 加法器。D/CL 条链的输出（CL=16 时为 8 个）再经过 2 级寄存加法树。延迟为
CL + 1 + 树级数（CL=16 时为 19 个周期），而加法树是 4 个周期；激活 scale 和权重 scale 的
延迟随之对齐（`LDOT`）。两者结果按位一致：求和都是精确整数。

在一个 DSP48E1 中打包两个 int8 × int8 乘积（“INT8 打包”技巧）在级联链上无法保持精确：
25 位 A 端口只剩下 18 位给低半乘积，其有符号和在最多 3 次累加后（若 -128 不出现则为 4 次）
就会溢出到高半乘积。为每条短链加纠正逻辑所耗 fabric 超过它省下的 DSP，因此该变体仍是一个
乘积一个 DSP。

## 面积与逻辑延迟（yosys synth_xilinx，仅 MXU，板卡参数：D=128，LANES=8，FIFO 1024）

| MCOLS | 实现 | LUT | FF | DSP | BRAM36（MXU） | ACT RAM BRAM36 | 逻辑延迟 | 估计 fmax |
|---|---|---|---|---|---|---|---|---|
| 2 | 加法树 | 14.3K | 10.3K | 270 | 1 + 57 BRAM18 | 33 | 6.19 ns | ~96 MHz |
| 2 | 级联 | 15.7K | 15.3K | 270 | 1 + 57 BRAM18 | 33 | 6.19 ns | ~96 MHz |
| 4 | 加法树 | 29.3K | 20.3K | 539 | 1 + 57 BRAM18 | 65 | 6.19 ns（`rx` 之前为 7.65） | ~96 MHz |
| 4 | 级联 | 31.9K | 30.0K | 539 | 1 + 57 BRAM18 | 65 | 7.65 ns（`rx` 之前） | ~78 MHz |
| 8 | 加法树 | 59.6K | 39.5K | 1078 | 1 + 57 BRAM18 | 129 | 8.20 ns（`rx` 之前为 10.43） | ~72 MHz |
| 8 | 级联 | 65.7K | 58.6K | 1078 | 1 + 57 BRAM18 | 129 | 10.63 ns（`rx` 之前） | ~57 MHz |
| 16 | 加法树 | ~120K（2 × MCOLS 8） | ~79K | ~2150 | 1 + 57 BRAM18 | 257 | 未完成（yosys 卡住） | - |

- DSP ≈ 每列约 134 个（128 个乘积 + fp32 scale 乘法器）：yosys 已把加法树的每个乘积映射到
  一个 DSP48E1 乘法器；加法树的加法器在 fabric 中（每列约 2.4K LUT）。
- yosys 不会把级联的 `P = PCIN + M` 吸收进 DSP（它保留 fabric 加法器并把 skew 映射成 SRL），
  所以它的级联 LUT 计数不等于 Vivado 的结果。Vivado 会把这种模式推断为 PCIN 级联；预期的
  级联 MXU 应为：加法树的 LUT 数减去加法树（每列约 2.4K LUT），再加上激活 skew（每列约
  1K SRL），即每列少约 1.4K LUT，而且点积完全离开 fabric 时序路径。
- 逻辑延迟随 MCOLS 增长（4 时 7.6 ns，8 时 10.4 ns），原因是一条控制路径：drain 的
  bank 冲突 lane 选择（在 min(MCOLS, LANES) 个 lane 上串行）同时馈给 RMAX 比较和动态索引
  写。本研究的做法是把 RMAX 比较在 drain 之后寄存一个周期（`rx`，按位一致，`c_drained` 会
  等它）：MCOLS 4 因此降到 6.19 ns（与 MCOLS 2 相同的公共 fp 数据通路）。MCOLS 8 仍剩一条
  8.2 ns 路径，即 8 lane 选择本身馈给 `dj`；其余端点都在 6.6 ns 以下。
- 估计 fmax = 1 / (1.6 × 逻辑延迟 + 0.5 ns)（综合工作流使用的布线余量）。
- ACT RAM（在 MXU 之外）每次读取 MCOLS × 1024 位，深 128 块：16 × MCOLS 个 BRAM36 再加一个
  （MCOLS 2 时为 33，与综合出的 `otpu_actram` 一致）。

### 整板估算

当前 slice 各单元在 MCOLS 2 下（综合工作流，同一流程）：VPU 52.9K LUT，seq 21.1K，
TMEM 17.6K，quant 16.0K，MXU 14.3K，ACT 5.2K，DMA/AXI/coll/ctrl 6.8K：合计约 134K LUT、
416 DSP、约 603 BRAM36（其中 TMEM 512）。XDMA + 2 × MIG 再加约 45K LUT 和约 40 BRAM36。
xc7k480t 资源为 298.6K LUT、1920 DSP、955 BRAM36。

| MCOLS | 实现 | 整板 LUT | 整板 DSP | 整板 BRAM36 | 是否放得下？ |
|---|---|---|---|---|---|
| 2 | 加法树 | ~179K（60%） | 416（22%） | ~643（67%） | 可以（当前构建） |
| 4 | 加法树 | ~199K（67%） | 685（36%） | ~675（71%） | 可以 |
| 8 | 加法树 | ~240K（80%） | 1224（64%） | ~739（77%） | LUT/布线紧张 |
| 8 | 级联（Vivado） | ~221K（74%） | 1224（64%） | ~739（77%） | 可以，前提是 Vivado 能吸收级联 |
| 16 | 任意 | ~320K（107%） | ~2300（120%） | ~867（91%） | 不可以：DSP 与 LUT 超限 |

## 性能（RTL 实测的 MLP 层，外推到 Qwen3-0.6B）

`tools/mxu_bench.py` 在板卡配置下的 RTL 上运行一个 Qwen3-0.6B 规模的 MLP 层
（H=1024，F=3072，9.4 MB int8；AXI DRAM 模型，100% 带宽，延迟 30），M = 1..16 行。
每次权重遍历（一次 pass 最多服务 MCOLS 行）的周期数：

| MCOLS | M=1 | M=2 | M=4 | M=8 | M=16 | roofline（M=1） |
|---|---|---|---|---|---|---|
| 2 | 80,516 | 80,900 | 80,770 | 80,806 | 80,851 | 74,112 |
| 4 | 80,516 | 80,900 | 81,861 | 81,892 | 81,907 | 74,112 |
| 8 | 80,516 | 80,900 | 81,861 | 84,517 | 84,246 | 74,112 |
| 16 | 80,516 | 80,900 | 81,861 | 84,517 | 118,647 | 74,112 |

在 8 行以内，一次 pass 比权重 roofline 只贵约 8%。到 16 行时 pass 长了 47%：每行的向量
工作（2 条复合 VPU lane 为 SiLU 做 exp2/recip，以及量化）已经无法再藏在权重流下面。级联在
每条 MM 链上多付 15 个延迟周期（M=1 时 80,533 对 80,516 周期；M=8 时 84,531 对 84,517），
可以忽略。

整模型：`tools/bench_llm.py --mcols M --bw 80 --ctx 512 --prompts 512`（批量 decode 和
8 行分块 prefill，qwen3_rows；RTL，80% DRAM 带宽，100 MHz，上下文 512）。MCOLS 16 无法这样
测量（prefill 块最多 8 行）；它那一行是用 `tools/mxu_bench.py` 的推算按实测 MCOLS 8 结果缩放
得到的。该推算模型（权重遍历 + 每序列 KV，LM head 每个 prompt 一次）在 MCOLS 2 下与实测相差
约 10% 以内，但在 8 下偏乐观（prefill 156 对 109，b=8 为 105 对 77）：attention 和每行的
向量工作会随行数增长。

| MCOLS | 实现 | LUT（整板） | DSP | BRAM36 | 估计 fmax | prefill@512 tok/s | decode b1 | b2 | b4 | b8 | TTFT@512 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2 | 加法树 | ~179K | 416 | ~643 | ~96 MHz | **38.9** | 15.5 | 28.1 | 28.2 | 28.3 | **13.2 s** |
| 4 | 加法树 | ~199K | 685 | ~675 | ~96 MHz | **68.4** | 15.5 | 28.1 | 48.9 | 49.1 | **7.5 s** |
| 8 | 加法树 | ~240K | 1224 | ~739 | ~72 MHz | **109.1** | 15.5 | 28.1 | 48.9 | 76.7 | **4.7 s** |
| 16 | 加法树 | ~320K | ~2300 | ~867 | - | ~157（推算） | 15.5 | 28.1 | 48.9 | 76.7 | ~3.3 s（推算） |

b=1 的 decode 在任何位宽下都相同（受 DRAM 限制）。b=2..8 能放大到 min(b, MCOLS)，因为多行
共享权重流；prefill 随 MCOLS 线性提升（4 时 1.76 倍，8 时 2.8 倍）。级联实现的周期数相同
（见上）。

## 建议

**板卡采用 MCOLS = 4 加加法树（IMPL=0）。** 它在带 XDMA + 2 × MIG 的 xc7k480t 上仍有余量
（约 67% LUT、36% DSP、约 71% BRAM36），单流 decode 保持不变（80% 带宽下 15.5 tok/s，在任何
位宽下都受 DRAM 限制），同时把 prefill 提到 1.76 倍（68 对 39 tok/s）、b=4 时 decode 提到
1.74 倍（49 对 28 tok/s）、TTFT@512 从 13.2 s 降到 7.5 s。把 RMAX 比较寄存后，其 MXU 逻辑
延迟为 6.19 ns，与 MCOLS 2 及其它 slice 单元相同（VPU 6.06、量化器 6.32 ns）。

- **MCOLS = 8** 是进取目标：prefill 2.8 倍（109 tok/s），b=8 decode 77 tok/s，
  TTFT@512 4.7 s，仍放得下（1224 DSP），但 LUT 占用约 80%，且还剩一条 8.2 ns 的控制路径：
  drain 在 8 个 lane 上串行的 bank 冲突选择馈给 `dj`。把该选择流水化（提前一个周期算出下个
  周期的 lane 组），并先在 Vivado 中查看 MCOLS 4 构建的利用率/时序，再决定是否推进。
- **MCOLS = 16 放不下**：仅 MXU 就约 2150 DSP（器件只有 1920），LUT 约 107%；而且 16 行时
  每行的向量工作已让每次 pass 成本高出 47%。
- **级联（IMPL=1）**：按位一致且周期中性，但只有在 LUT 成为瓶颈时才值得（Vivado 下 MCOLS 8，
  估计少 19K LUT）。在 yosys 下它更大（不吸收 PCIN）。保持加法树为默认；级联继续留在
  `MXU_IMPL=1` 后面，供 MCOLS 8 的 Vivado 试验使用。
- 一个 DSP48E1 放两个乘积在级联上无法保持精确（见上），所以 DSP 上限是一个 DSP 一个乘积：
  在该器件上 MCOLS ≤ 14，这还没算 slice 其余部分占用的 146 个 DSP。

## DDR3-1066 下核心侧的上限：端口宽度、时钟、VPU（2026-09-27）

问题：在使用 4-bit 全速权重（MM PAIR）时，是什么让 decode 无法跑在 DRAM 速度上，哪项改动
能提升它？目标：80% DRAM 效率，LFM2.5-230M 达到 88+ tok/s，Qwen3.5-0.8B 达到 24+ tok/s。

**各项上限。** 两个 x64 通道的 DDR3-1066 峰值是 17.07 GB/s。slice 每个核心周期最多取一个
128 字节块（两个 512 位 AXI beat，每通道一个，都在 core_clk 上；smartconnect 负责跨到 MIG
的 133 MHz ui_clk）。因此核心端口带宽为 128 B × f：100 MHz 时 12.8 GB/s（DRAM 峰值的 75%），
116 MHz 时 14.8 GB/s（87%），只有到 133 MHz 才与 DRAM 持平。在 100 MHz 下，无论做什么，
都达不到 80% DRAM 效率。

**DRAM 在流式阶段能给出多少。** 当核心与控制器同速时（模型的
`+axi_tpc=1 +axi_tpu=1`），权重流阶段能达到 DRAM 峰值的 88–92%（LM head 92.0%，
MLP 88.7–90.4%，conv 88.4%）：refresh、行切换和端口 A 的 scale 读取占掉其余部分。这是更宽或
更快的核心端口所能换来的极限。

### RTL（仿真）实测

`tools/perf_qwen.py --layers 0 --pos 128 --dram rbc --lat 38 --arc 4`，配合 DDR3-1066 时序
（`+axi_trp=3 +axi_trcd=3 +axi_tras=5 +axi_trc=7 +axi_trfc=22 +axi_trefi=1040 +axi_trmw=29`）、
`OTPU_PAIR=1`、fp4 层；核心时钟以比值 `+axi_tpc/+axi_tpu` 体现（4/3 = 100 MHz，
23/20 = 116 MHz，1/1 = 133 MHz）。tok/s = 该时钟下的周期数换算，不含主机时间。DRAM 效率 =
每 token 有效字节数 /（token 时间 × 17.07 GB/s）。L16：
`OTPU_LANES=16 OTPU_ULANES=8 OTPU_VPU_CL=2`。分支 `port` 在 152f9d4（带 main 的 ddr-attn
的 fp4-rebase）。

| 模型，权重 / LM head | 核心 | Mcycles/token | tok/s | DRAM 效率 | 核心端口占用率 |
|---|---|---:|---:|---:|---:|
| LFM2，   fp4 / int8      | 100 MHz | 1.480 | 67.5     | 62.4% | 83.3% |
| LFM2，   fp4 / int8      | 116 MHz | 1.491 | 77.8     | 71.9% | 82.6% |
| LFM2，   fp4 / int8      | 133 MHz | 1.610 | 82.8     | 76.6% | 76.6% |
| LFM2，   fp4 / fp4       | 100 MHz | 1.218 | 82.1     | 59.8% | 79.7% |
| LFM2，   fp4 / fp4       | 116 MHz | 1.231 | **94.2** | 68.6% | 78.8% |
| LFM2，   fp4 / int8，L16 | 116 MHz | 1.480 | 78.4     | 72.4% | 83.3% |
| Qwen3.5，fp4 / int8      | 100 MHz | 6.236 | 16.0     | 53.7% | 71.6% |
| Qwen3.5，fp4 / int8      | 116 MHz | 6.271 | 18.5     | 62.0% | 71.3% |
| Qwen3.5，fp4 / int8      | 133 MHz | 6.589 | 20.2     | 67.8% | 67.8% |
| Qwen3.5，fp4 / fp4       | 116 MHz | 5.285 | 21.9     | 57.2% | 65.7% |
| Qwen3.5，fp4 / int8，L16 | 116 MHz | 5.486 | 21.1     | 70.9% | 81.5% |
| Qwen3.5，fp4 / fp4，L16  | 100 MHz | 4.405 | 22.7     | 59.2% | 78.9% |
| Qwen3.5，fp4 / fp4，L16  | 116 MHz | 4.500 | **25.8** | 67.2% | 77.2% |

周期花在哪里（116 MHz）：

- **LFM2**：MM 阶段（MLP、conv、LM head）跑到核心端口的 97–99%。6 个 attention 层花掉
  328 K 周期处理 11.7 MB，仅为其字节数的 28%：这是依赖链上的小 MM，每个 QACT 之后都有 MXU
  空档（第一个 `attention.py` block 处就有一个 28 K 周期的空档）。正是这部分损失让 LFM2 停在
  80% 以下：若没有它，一个 token 约为 1.0 M 周期（约 85%）。
- **Qwen3.5**：DeltaNet mixer 花 2.78 M 周期处理 142 MB（占其字节数的 40%），其中 VPU 有
  97% 时间忙碌：fp4 下权重减半但状态相关的 pass 不变。换成 16 lane 后降到 2.00 M（56%）。
  此时它不再受 VPU 吞吐限制：完全去掉第二遍 RDOT（仅测时序、结果错误的实验）在 8 lane 下省
  344 K 周期，在 16 lane 下只省 8 K。在 16 lane 下，一个 DeltaNet 层（110 K 周期，roofline
  62 K）的 VPU 时间主要花在每层约 200 个小算子的延迟上（VOP.mul：4.2 K 的实际工作却占用
  51.6 K 忙周期），而 OUTER 与状态加载的 TMEM 写并行时只能跑到半速。

### 选项与排序

收益来自上表的推算（仿真周期），资源来自 yosys（`tools/synth/sta.sh`，仅逻辑）或 fp4pair 的
Vivado 综合（191.6 K LUT、283 DSP、550 RAMB36 + 22 RAMB18：占 xc7k480t 的 64% / 15% / 59%）。

1. **fp4 LM head**（d，字节更少；不改硬件）。LFM2 每 token 省 34 MB：116 MHz 下从
   77.8 提到 94.2 tok/s，100 MHz 下 82.1。Qwen3.5 省 127 MB：18.5 → 21.9（L16 时 25.8）。
   这是唯一能同时达到两个 tok/s 目标的改动；代价是精度（`docs/quant.md`：head 是最敏感的
   矩阵），属于产品决策。
2. **核心时钟 ≥ 114 MHz**（a，即 fmax 分支）。在 128 字节端口下，这是达到 80% DRAM 效率的
   前提（116 MHz 时上限 87%，100 MHz 时 75%）；在 100 MHz 基础上对所有模型提升约 15% tok/s。
3. **VPU 16 lane**（已有的 `make bit LANES=16`，MXU 和量化器仍为 8）。Qwen3.5 周期减少
   12.5%（fp4 层，任一 head）；LFM2 减少 0.7%。yosys：VPU 29.5 K → 58.3 K LUT，
   68 → 132 DSP，逻辑 4.39 → 5.02 ns；TMEM（板卡端口）12.1 K → 35.7 K LUT；DMA 与 coll
   再加 1.5 K：按 yosys 口径约 +54 K LUT（早先“+21 K”的估计偏低）。在今天的 64% 基础上，
   约为器件的 80%：在 114 MHz 下存在布线和 fmax 风险。
4. **LFM2 的 attention 链与 Qwen3.5 DeltaNet 的小算子**（编译器调度）。端口足够快之后，正是
   这些让两个模型都达不到 80%：LFM2 的 1.23 M 周期中约 240 K，Qwen3.5 的 4.5 M 中约 0.9 M
   （L16 下）。
5. **256 字节权重通路**（b）。每周期两个块：每通道在 core_clk 上一个 1024 位 AXI 端口
   （smartconnect 降为 MIG 的 512 位并跨时钟）、端口 B 读数据和块 FIFO 宽 2048 位
   （同样 RAMB36 数量，深度减半），以及一个 MXU：M = 1 时两组 DSP pair 各取自己的块
   （硬件上 MCOLS = 4；4-bit：每组内做列复用拆分，每周期四个 K 块并做 4 路 fp32 求和；
   int8：每组一个块，每周期两个）、QACT 每行写四次、16 字节的 scale 读取。它把 MM 阶段从
   核心的 128 B/周期推到 DRAM 的 88–92%：116 MHz 下 MM 阶段 +4–5%（86% → 约 90% 峰值）；
   100 MHz 下 +21%（LFM2 fp4 在 100 MHz 约 94 tok/s，Qwen3.5 fp4 / L16 约 25）。预估成本：
   MXU +13–15 K LUT、+130 DSP（每对列的第二组 DSP pair；`docs/quant.md` 的代理估计：每增加
   一条块数据通路 +6.1 K LUT）、ACT RAM +32 RAMB36、smartconnect 的 1024 位端口 +5–10 K
   LUT、适配器 +3 K：合计约 +25–35 K LUT。只有当时钟停留在 100 MHz 附近时才值得：到 114+
   时，它已是本清单中每 LUT 收益最小的一项。
6. **分频时钟**（c）：适配器或 MXU 跑在 MIG 的 133 MHz。单独做它没有任何收益：上限是 MXU
   每个核心周期消费的块数，而不是 AXI 侧时钟。它只作为选项 5 的 CDC 部分才有意义，而
   smartconnect 已经提供了这一跨时钟。

**建议。** 保留 128 字节端口并把时钟提到 114–116 MHz（2）；确定 fp4 LM head（1）；只有在
Vivado 运行表明 LANES=16 在那时钟下放得下之后才构建（3）；下一轮编译器工作投入到 LFM2 的
attention 链和 Qwen3.5 DeltaNet 小算子延迟（4）。若时钟无法离开 100 MHz，则退回到 256 字节
通路（5）。
