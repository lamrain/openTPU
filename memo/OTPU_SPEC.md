# openTPU 规格书（Spec）

> 本文从 `docs/` 与 `rtl/` 归纳，作为 openTPU 的"规格书"查阅用。权威实现细节仍以
> `docs/isa.md`（ISA 契约）、`docs/observability.md`（寄存器/计数器/trace）、
> `targets/*.toml` + `opentpu/target.py`（配置）为准；本文每节末尾给出出处。

## 0. 概述

openTPU 是一个按 slice 复制的 AI 加速器核，主要计算单元为 **MXU（int8/4-bit 乘加阵列）**
与 **VPU（fp32 向量单元）**，配有 **DMA**、**quantizer**，以及片上的
**TMEM**（fp32 工作区）与 **ACT RAM**（int8 驻留操作数）。指令为固定 8 个 32-bit word 的
定长编码，执行**严格按程序序、每条指令完成后才发射下一条**；程序需在编译期静态排布地址、
片上存储与数据搬运。

设计契约由三方共享：编译器（`opentpu/compiler.py`）、位精确指令集模拟器
（`opentpu/isasim.py`）、RTL（`rtl/`）。**三者对写入 TMEM / DRAM 的每一个 bit 必须一致。**

---

## 1. 机器模型与可配置参数

### 1.1 机器模型

- 共 **S 个 slice**。每个 slice 独立拥有：sequencer（16 × 32-bit 寄存器，`R0` 恒读 0）、
  指令存储器（IMEM）、私有 DRAM、TMEM、ACT RAM、MXU、VPU、quantizer。
- **slice 之间不共享任何存储**，唯一的协作单元是 collective（`GATHER`、`BAR`）。
- MXU 从 DRAM 自行预取流式操作数（权重）。

### 1.2 寄存器

| 寄存器 | 说明 |
|---|---|
|      `R0` | 恒为 0 |
|  `R1..R7` | 通用寄存器（地址常用） |
| `R8..R15` | 每次 run 开始时装入 run 参数 `ARG0..ARG7`；`R0..R7` 为 0 |
|      `PC` | 指令地址 |

地址形如 `R[x] + imm`；计数 / 形状 / 步长均为立即数（与寄存器字段无关，例外：`LOOP` 的
次数为 `R[ra] + w2`，`MM` 的 `M/N/KB` 等见 §6）。

### 1.3 架构参数（`[arch]`：程序可见）

| 参数 | 含义 | 测试默认 | 设计点 / YPCB-00338（m4） | m8 变体 |
|---|---|---|---|---|
| `S`          | slice 数 | 1 | **1** | 1 |
| `D`          | MXU 深度 = 量化块大小（字节 / 每个 int8 元素）；也是 DRAM chunk 的字节数 | 32 | **128** | 128 |
| `MCOLS`      | MXU 列数（一次可出的输出行数上限） | 8 | **4** | 8 |
| `ACT_ROWS`   | ACT RAM 行数 = 单条 MM 的驻留行数上限；≥ `MCOLS` | `MCOLS` | **16** | 16 |
| `ACT_BLOCKS` | ACT RAM 的块数（每行） | 64 | **128** | 128 |
| `TMEM_WORDS` | TMEM 字数（32-bit） | 2^16 | **65536（256 KiB）** | 131072（512 KiB） |
| `IMEM_WORDS` | 指令存储器字数（每指令 8 word） | 2^16 | **32768（4096 条指令）** | 32768 |
| `DRAM_BYTES` | 每 slice 的逻辑 DRAM 字节数 | — | **4 GiB** | 4 GiB |
| `LANES`      | TMEM bank 数（低地址位选 bank） | 8 | **8** | 8 |
| `PAIR`       | 支持 `MM PAIR` / `QACT DUP`（4-bit 列复用） | — | **true** | true |
| `DSTEP`      | 支持 `DSTEP`（DMA 直接做 DeltaNet 步） | — | **true** | true |
| `STREAM`     | 支持 `STREAM` 的硬件子集 | — | **true** | true |
| `SEQ_WC`     | sequencer 接受每个程序的 wait entries（WAITC，实验特性） | — | **true** | true |

### 1.4 微架构参数（`[uarch]`：只影响时序 / 面积，不影响程序语义）

| 参数 | 默认（YPCB-00338） | 说明 |
|---|---|---|
| `MXU_IMPL`     | **2**        | 2 = systolic（唯一实现） |
| `MXU_CL`       | **16**       | 级联链长度（每条链的乘积个数） |
| `MXU_E`        | **4**(m8: 8) | MXU 尾部（epilogue）lane 数 |
| `VPU_CL`       | **2**        | 带复合函数的 VPU lane 数 |
| `ULANES`       | **8**        | MXU / quantizer 使用的 TMEM lane 数（≤ `LANES`） |
| `TMEM_IMPL`    | **3**        | TMEM 实现方式（0/1/3） |
| `FIFO_DEPTH`   | **1024**     | MXU chunk FIFO 深度（一条流式行须能放进 FIFO） |
| `WIN`          | **16**       | sequencer 窗口（同时在途的指令数） |
| `RPB` / `WPB`  | 0 / 1        | 每 bank 每周期 TMEM 读 / 写数 |
| `PQ_WIN`       | **1024**     | P/Q 计数窗口周期数 |
| `TRACE_DEPTH`  | **16384**    | trace 环形缓冲深度 |
| `CHASH`        | **true**     | 通道交织按 chunk 奇偶哈希 |

Slice 内部仲裁（`rtl/top/otpu_slice.sv` 头部注释）：
- **TMEM**：每 bank 每周期 3 读 + 1 写；按 `DMA → COLL → VPU → MXU drain → QUANT` 全有或全无授权；
- **DRAM 端口 B**：DMA 优先，然后 MXU 权重流（读响应按 tag 回送）；
- **DRAM 端口 A**：MXU scale 流（读）；QST 写走独立标量写端口 SW。

### 1.5 平台（`[platform]` / `[tech]`）

| 项 | YPCB-00338 |
|---|---|
| FPGA    | Xilinx Kintex-7 `xc7k480tffg1156-2` |
| 核频率   | 133.33 MHz |
| 内存     | 2 × DDR3-1066（LiteDRAM），每通道 2 GiB，每 slice 2 通道 |
| 主机接口  | PCIe Gen2 x8（Xilinx XDMA） |
| 平台 ID  | 1 |
| DSP     | DSP48E1（`rtl/tech/xilinx7`） |

---

## 2. 存储器层次

### 2.1 DRAM

- 字节寻址、小端，按 32-bit 字访问；**所有字访问与 MXU chunk 读必须 4 字节对齐**。
- **只有 `QST` 写单字节。**
- 通道交织：逻辑地址按 64 字节 beat 交织到多个物理通道（见 §9.2）。
- MXU 流式读整块的 D-byte DRAM chunk（`sa` 与 `rs` 必须是 D 的倍数）。

### 2.2 TMEM

- 32-bit 字寻址，存 fp32 的原始 IEEE 位。
- `LANES` 个 bank，由地址低位选择；一次 MM 的 M 个结果落在 `out + j*row_stride`，
  编译器保证行步长为奇数使它们落在不同 bank（否则 RTL 报致命错误）。

### 2.3 ACT RAM

- `ACT_ROWS` 行 × `ACT_BLOCKS` 块 × `D` 个 int8。
- 每 (行, 块) 有一份 **scale record**：行的 fp32 标度 `Sa[r][k]`，以及 4 个 8-bit 偏移
  `da[r][k][b]`（每个对应 `D/4` 个元素的子块；子块标度为 `Sa * 2^-da`）。
- **只由 `QACT` 写，只由 `MM` 读。**

### 2.4 IMEM

- 每条指令 8 个 32-bit word。板级 `IMEM_WORDS = 32768` → **4096 条指令**。

### 2.5 容量换算（YPCB-00338 m4）

| 存储 | 容量 |
|---|---|
| TMEM | 65536 × 4 B = 256 KiB |
| ACT RAM | 16 行 × 128 块 × 128 B = 256 KiB（+ scale record 16 × 128 × 8 B = 16 KiB） |
| IMEM | 4096 条指令（32768 字 = 128 KiB） |
| DRAM | 4 GiB / slice（2 通道 × 2 GiB） |

---

## 3. 执行模型

- **严格按序**：一条指令的所有写对后续指令可见后，下一条才开始（`MM` 的权重流在 MXU 内部预取）。
- **单元划分**（WAITC 的等待项用此编号）：U0 DMA（`LD ST DSTEP STREAM WAITW`）、
  U1 MXU（`MM`）、U2 quantizer（`QACT QST`）、U3 VPU（`VOP`）、U4 collective（`BAR GATHER RLD`）。
- 各单元按程序序发射；在等待项（WAITC）模型下，**VPU 例外**：它发射满足等待条件的最老指令，
  **VOP 可乱序完成**（同一单元内其余单元仍按序完成）。
- **两种依赖机制**：
  1. 常规构建：sequencer 内的 **scoreboard** 自动跟踪依赖（`docs/scoreboard.md`）；
  2. `SEQ_WC` 构建（实验特性）：**程序自带 wait entries**（每指令 1 个 64-bit 条目：7 个
     4-bit 计数 + 31-bit VPU 掩码），由 `opentpu/waits.py` 从程序算出。
- **循环**：`LOOP` 体为紧随其后的 `w1` 条指令，执行 `R[ra] + w2` 次（0：跳过）；最多嵌套 4 层。
- **窗口**：sequencer 窗口 `WIN = 16`；一台按序发射的单元上，"16 条之前"的指令必已完成。
- **程序运行**：一次 run 以 `R8..R15 = ARG0..ARG7` 开始；`HALT`（可带 `CHAIN`）结束。

---

## 4. 数值规范（fp32）

- IEEE-754 binary32：`add/sub/mul` 采用 **roundTiesToEven**，并有**flush-to-zero**：
  denormal 输入按带符号零处理；结果按 IEEE 舍入到 subnormal 网格若成 denormal，则替换为带符号零
  （但乘到 `2^-126` 的结果保留）。
- 零和的符号遵循 RNE：精确抵消得 `+0`（`x-x`、`x+(-x)`、`+0+(-0)`）；`(-0)+(-0) = -0`；
  因 flush 而成的零取精确和的符号。
- 这是**故意非完整 IEEE**：只有 RNE（无序模式寄存器）、无异常标志；溢出为 ±inf，非法运算为
  规范 NaN `0x7FC00000`。
- 比较为全序：`-inf < ... < -0 < +0 < ... < +inf < NaN`（符号-幅度位序）；因此 max/min 归约
  与顺序无关。
- **复合函数**是固定的 `add/mul` 序列（保证位精确），见 `docs/isa.md`：
  - `i2f(i)`：有符号整数 → fp32，RNE。
  - `exp2(x)`：`x < -126 → +0`，`x ≥ 128 → +inf`；`i=floor(x)`，`p=C7`，`p = p*f + Ck`
    （k=6..0），系数为 `3F800000 3F317218 3E75FDE9 3D63593E 3C1D8534 3AAFE2F6 3916C07C 37B3C7D6`。
  - `recip(x)`：零返回 `+0`；`|x| ≥ 2^126` 返回带符号零；以 `y = 0x7EF311C3 - bits(a)` 起步，
    做两次 Newton `y = y*(2 - a*y)`，再一步 `y = y*e + y`（`e = 1 - a*y`）。
  - `rsqrt(x)`：`x ≤ 0` 与 `+inf` 返回 `+0`；按指数对 `x` 缩放 ±4 个指数位，初值
    `0x5F3759DF - (bits(x')>>1)`，两次 Newton，再一步修正。
  - `log2(x)`：`±0 → -inf`，`x<0` 或 NaN → 规范 NaN，`+inf → +inf`；以 minimax 多项式
    `C1..C9` 求 `log2(1+t)/t`。
  - `max(a,b)` / `min(a,b)` 用全序定义。
- **求和**：VOP 的行归约用 `isum_P`（P=64）；行内不足 64 补 `+0`。`RSUM / RSSQ / RDOT`
  使用该定义；`MM` 为精确整数累加。
- `q8(x)`：就近偶数舍入到整数，饱和到 `[-127, 127]`；NaN → 0。

---

## 5. 量化

### 5.1 行量化（`QACT` 与 `QST` 共用）

对一行 `x[0..n)` 及其分组（`QACT`：每 `D/4` 元素的子块；`QST`：D-block；`ROW` 模式：全部 `d=0`）：

```
amax = max |x|                                   （按 flush 后的位，同 RMAX）
S    = amax == 0 ? 0 : amax * f32(1/127)          行标度
inv  = amax == 0 ? 0 : 127 * recip(amax)
a_g  = max |x| over group g
d_g  = (a_g == 0 or ROW) ? 0
       : min(31, e(amax) - e(a_g) - (f(a_g) > f(amax) ? 1 : 0))
q[i] = q8(x[i] * (inv * f32(2^d_g)))              i ∈ group g；两次舍入乘法
```

`d_g` 是满足 `a_g * 2^d ≤ amax` 的最大 `d ≤ 31`，即每组用 `S * 2^-d_g` 量化。

### 5.2 权重格式（`MM` 的 `WF`）

| `WF` | 名称 | 元素 | 移位窗口 `W` |
|---|---|---|---|
| 0 | int8 | int8 | 16 |
| 1 | int4 | int4（-8..7，两元素一字节） | 11 |
| 2 | fp4 | E2M1（`{0,1,2,3,4,6,8,12}`，bit3 符号） | 11 |
| 3 | nvfp4 | E2M1，E4M3 组标度 | 13 |

**scale row 布局**（每权重行 `n` 从 `ssa + n*srs` 开始，含行标度 `Sw[n]`）：

| `WF` | scale row | 块 `k` 的 `dw` 与 `m` |
|---|---|---|
| 0 int8 | `Sw`，随后每块 1 字节 | `dw` = 字节 `4 + k0 + k`；`m = 1` |
| 1/2 int4/fp4 | `Sw`，1 个保留字，随后每块 1 字 | 字 `8 + 4*(k0+k)`：`dw = bits[7:0]`，子块 `b` 的 `m = bits[8+6b +: 6]`（0..63） |
| 3 nvfp4 | `Sw`，3 个保留字，随后每块 2 字 | 字节 `16 + 8*(k0+k) + g`：E4M3 标度 `s`（`s[7]=0`），`E=s[6:3]`，`M=s[2:0]`，`m = E ? 8+M : M`，`dw = 15 - max(E,1)` |

权重值 = `w * m * 2^-dw * Sw[n]`（NVFP4：E4M3 值 `m * 2^(max(E,1)-10)` 乘 `2^-5 Sw[n]`）。
`ssa`、`srs` 的对齐：int8/RSC 为 4 字节，int4/fp4 为 8，nvfp4 为 16。

---

## 6. 指令集

### 6.1 编码

每条指令 8 个 32-bit word `w0..w7`：

```
w0 = opcode[7:0] | ra[11:8] | rb[15:12] | rc[19:16] | rd[23:20] | flags[31:24]
```

地址为 `R[x] + imm`；计数、形状、步长为立即数（`LD/ST` 的 `n`、`QACT` 的 `w2/w3`、
`GATHER` 的 `w3` 除外，它们由寄存器字段承载的部分见各指令）。

### 6.2 opcode 表

| op | 名称 | 语义（摘要） |
|---|---|---|
| 0x00 | NOP    | — |
| 0x01 | HALT   | 停止本 slice；flags bit0 `CHAIN`：随后从 `R[ra]` 加载 `R[rb]` 条指令继续 |
| 0x02 | LI     | `R[rd] = w1` |
| 0x03 | ADDI   | `R[rd] = R[ra] + w1` |
| 0x04 | LOOP   | 体为下 `w1` 条指令，执行 `R[ra] + w2` 次；嵌套最多 4 层 |
| 0x05 | BAR    | 等待所有 slice 到达 `BAR` |
| 0x06 | RLD    | `R[rd] = f2i(T[R[ra]+w1])`，flags：bit0 `RAW`（取位模式）、bit1 `MUL`（乘 `R[rb]+w2`）、bit2 `BOUND`（`w3 ≤ v ≤ w4`） |
| 0x07 | WAITW  | DMA 读 `M32[R[ra]+w1]` 直到 `cmp(v & w4, R[rc]+w3)` 成立，写回 `T[R[rb]+w2]`；flags[1:0]：0 EQ、1 NE、2 GE；`w5` 轮询间隔，`w6` 超时（0=无） |
| 0x10 | LD     | DRAM→TMEM：`T[R[rb]+w2+i] = M32[R[ra]+w1+4i]`，`i < n`（`n = w3`） |
| 0x11 | ST     | TMEM→DRAM：`M32[R[ra]+w1+4i] = T[R[rb]+w2+i]`，`i < n`（`n = w3`） |
| 0x12 | DSTEP  | 一次 Gated DeltaNet head step（DMA 在 DRAM 上就地完成），见 §6.6 |
| 0x13 | STREAM | 通用行流处理（A/SCALAR/U/Q 四种模式），硬件子集见 §6.7 |
| 0x20 | MM     | 矩阵乘（ACT RAM 驻留 × DRAM 流式），见 §6.3 |
| 0x21 | QACT   | TMEM 行量化写入 ACT RAM |
| 0x22 | QST    | TMEM 行量化写入 DRAM 字节 |
| 0x30 | VOP    | TMEM tile 上的向量运算，见 §6.5 |
| 0x40 | GATHER | 跨 slice 全收集（`dst` 在每 slice 相同） |

### 6.3 `MM`（0x20）

字段：`sa = R[ra]+w1`（流式行，字节）、`ssa = R[rb]+w2`（权重 scale 行，字节）、
`out = R[rc]+w3`（TMEM 字）、`N = w4[15:0]`、`KB = w4[23:16]`、`k0 = w4[31:24]`、
`rs = w5`（行步长，字节）、`ors = w6[15:0]`（输出行步长，字）、`M = w6[23:16]`、
`ab = w6[31:24]`（首个 ACT RAM 块）、`srs = w7`（scale 行步长，字节）。

flags：bit0 `UNIT`（无 scale 行，`Sw=1, dw=0, m=1`）、bit1 `ACC`（累加到 `out`）、
bit2 `RMAX`（额外写每行最大值到 `T[out + M*ors + j]`）、bit3 `ASCALE`（需 `UNIT+ACC`；
`ssa` 为 M 个 fp32 因子的 TMEM 地址，先 `y = T[out + j*ors + n] * T[ssa + j] + y`）、
bits5:4 `WF`、bit6 `PAIR`（4-bit 满速率，见 §6.3.1）、bit7 `RSC`（每个 scale 行仅 `Sw[n]`）。

**语义**（每个输出是一次精确整数累加 + 一次 fp32 尾级）：

```
W = 16 (WF 0) | 11 (WF 1,2) | 13 (WF 3)
for n in 0..N-1:
  for j < M:
    acc = 0                                  精确整数（|acc| < 2^47）
    for k in 0..KB-1:
      r = PAIR and k odd ? j + M : j
      for 每个组 g of block k（b 为子块）:
        c   = Σ_{i∈g} ACT[r][(ab+k)*D + i] * w[i]          精确
        sh  = W - dw(n,k,g) - da[r][ab+k][b]
        acc = acc + (sh >= 0 ? m(n,k,g) << sh : 0) * c
    y = (i2f(acc) * Sw[n]) * (Sa[j][ab] * f32(2^-W))       三次舍入乘法（FTZ）
    if ASCALE: y = T[out + j*ors + n] * T[ssa + j] + y
    elif ACC:  y = T[out + j*ors + n] + y
    T[out + j*ors + n] = y
```

约束：`N ≥ 1`、`KB ≥ 1`、`0 < M ≤ ACT_ROWS`；`RMAX/ASCALE/PAIR` 需 `M ≤ MCOLS`
（PAIR：`2M ≤ MCOLS`）；`M > MCOLS` 时流式行必须能放进 MXU chunk FIFO
（int8：`KB` 块；4-bit：`ceil(KB/2)`；板卡 FIFO_DEPTH=1024）。

#### 6.3.1 `PAIR`（列复用）

4-bit `MM` 每周期处理一个块（半个 chunk）。`PAIR` 允许每周期处理整 chunk（当行数 `≤ MCOLS/2`）：
空闲列 `M..2M-1` 接管奇数块。输出行 `j` 的偶数块来自 ACT 行 `j`，奇数块来自 ACT 行 `j+M`
（由 `QACT DUP` 填成同一行）。结果是同一整数，**不改变任何输出 bit**。

### 6.4 `QACT` 与 `QST`

**QACT**：`src = R[ra]+w1`，`rows = w2[7:0]`，`ab = w2[15:8]`，`KB = w2[31:16]`，
`srs = w3`。flags：bit0 `ROW`、bit1 `CSCALE`（按列乘 `T[w4+c]`）、bit2 `RSCALE`（按行乘
`T[w5+r]`）、bit3 `DUP`（`2*rows ≤ MCOLS`，行 `r+rows` 收到与 `r` 相同的字节与 scale）。
每行按 §5.1 量化，写入 `ACT[r][(ab+k)*D + i]`、`Sa[r][ab+k]`、`da[r][ab+k][b]`。

**QST**：`src = R[ra]+w1`、`dst = R[rb]+w2`、`sdst = R[rc]+w3`、`rows = w4[15:0]`、
`KB = w4[31:16]`、`srs = w5`、`drs = w6`、`es = w7`（元素步长，字节）。
flags：bit0 `ROW`、bit1 `HALF`（仅 `ROW` 模式，只写前 `KB*D/2` 元素）。
每行按 §5.1 量化（分组为 D-block），元素 `c` 写到 `dst + r*drs + c*es`；
`ROW` 模式下写 `S` 到 `sdst + r*4`；否则写 int8 scale 行到
`sdst + r*(4 + 4*ceil(KB/4))`（字 `S` + 每块字节 `d_k`）。

### 6.5 `VOP`（0x30）

字段：`dst = R[ra]+w1`、`a = R[rb]+w2`、`b = R[rc]+w3`（TMEM 字）、`rows = w4[15:0]`、
`cols = w4[31:16]`、`drs = w5[15:0]`、`ars = w5[31:16]`、`brs = w6[15:0]`、
`func = w6[23:16]`、`bmode = w6[25:24]`、`imm = R[rd]+w7`。

`B(r,c)` 由 `bmode` 决定：0 = `T[b + r*brs + c]`、1 = 每行 `T[b + r*brs]`（`brs=0` 为整 tile
共享标量）、2 = 每列 `T[b + c]`、3 = `imm`。`A(r,c) = T[a + r*ars + c]`。

逐元素函数写 `T[dst + r*drs + c] = f(A,B)`；归约写 `T[dst + r*drs] = fold(A(r,0..cols-1))`
（从 `c=0` 顺序折叠）。

| func | 名称 | 结果 |
|---|---|---|
|  0 | ADD     | `A + B` |
|  1 | SUB     | `A - B` |
|  2 | RSUB    | `B - A` |
|  3 | MUL     | `A * B` |
|  4 | MAX     | `max(A,B)` |
|  5 | MIN     | `min(A,B)` |
|  6 | OUTER   | `A * Dv(c) + B(r) * Cv(c)`，原地 |
|  8 | COPY    | `A` |
|  9 | EXP2    | `exp2(A)` |
| 10 | RECIP   | `recip(A)` |
| 11 | RSQRT   | `rsqrt(A)` |
| 12 | ABS     | `abs(A)` |
| 13 | FILL    | `B`（不读 A） |
| 14 | EXP2SUB | `exp2(A - B)`（softmax 融合步） |
| 15 | LOG2    | `log2(A)` |
| 16 | RSUM    | `isum_64(A(r, 0..cols-1))` |
| 17 | RMAX    | 行内最大值（全序，任意顺序一致） |
| 18 | RSSQ    | `isum_64(A*A)`（平方和） |
| 19 | RDOT    | `isum_64(A*B)`，B 任意 `bmode` |
| 20 | ARGMAX  | 行 RMAX 值 + 首次达到该值的列号（`i2f(c + base)`） |

`ARGMAX` 每行写一对：`T[dst+r*drs]` = 最大值，`T[dst+r*drs+1]` = 列号（`base = R[rd]+w7`
为有符号整数）。`rows > 1` 需 `drs ≥ 2`。

`OUTER`：`T[dst+r*drs+c] = add(mul(T[dst+r*drs+c], Dv(c)), mul(B(r), Cv(c)))`；
`B` 必须按行（`bmode 1`）；`Cv(c) = T[imm+c]`，`Dv(c) = T[a+c]`（flags bit0 `DSCALAR` 时
取 `T[a]`；bit1 `DONE` 时为 1.0 且不读 `a`）；`cols ≤ 256`。

### 6.6 `DSTEP`（0x12）

一次 Gated DeltaNet head step，由 DMA 在 DRAM 的 fp32 状态上就地完成（状态不进 TMEM）。
字段：`dram = R[ra]+w1`（字节，chunk 对齐）、`qk = R[rb]+w2`、`v = R[rc]+w3`、
`rows = w4[15:0]`（1..256）、`cols = w4[31:16]`（64/128/192/256）、`g = w5`、`o = w6`、
`gs = w7`；flag bit0 `ZERO`（状态视为 0 且不读，位置 0 用）。

```
kv = RDOT(St, k)                     isum_64 行点积
d  = MUL(SUB(v, MUL(kv, e)), beta)
St = OUTER(St, e, d, k)              add(mul(St, e), mul(d(r), k(c)))，DRAM 原地
o  = RDOT(St, q)                     写入 T[o + r]
```

与对应的 VOP 序列逐位一致。无此特性的 bitstream 置 `CAPS bit6 = 0`。

### 6.7 `STREAM`（0x13）

`DSTEP` 的泛化：对一个行流做一趟处理，模式有 **A**（行点积）、**SCALAR**（每行少量标量运算）、
**U**（`Y = S*G + D*B`）、**Q**（对 Y 做点积）。详述见 `docs/stream.md`；硬件执行子集由
`CAPS bit26` 宣告：DRAM 状态、就地或 chunk 对齐的 `dst`、行 ≤ 256、列 64..256、state-step 模式。

### 6.8 `HALT CHAIN`（0x01 flag bit0）

`HALT` 除了停止本 slice，还从 DRAM 地址 `R[ra]`（chunk 对齐）加载 `R[rb]` 条指令进 IMEM 并
启动：`R0..R7=0`、`R8..R15` 为本次 run 的参数；TMEM、ACT RAM、DRAM 保持不变。板上 RUN 保持置位，
`CYCLES` 继续计数。

### 6.9 等待项（WAITC 构建，`SEQ_WC`）

每条指令附带一个 64-bit 等待项（不属于 8-word 指令本身）：
- `w0`：7 个 4-bit 计数 `k_j = w0[4j+3:4j]`（j = 0,1,2,4 对应 U0 DMA、U1 MXU、U2 QUANT、U4 COLL）；
  `k_5`/`k_6` 为 `MM` 权重流（DRAM 读）对 U0、U2 的等待；
- `w1`：31-bit VPU 掩码 `vmask = w1[30:0]`，bit `r-1` 表示等待其之前第 `r` 个 `VOP` 完成。

`k_j = 0` 表示该单元无等待。等待项由 `opentpu/waits.py` 从程序算出，与指令一同加载
（程序镜像 = 指令补齐到 chunk + 每指令一个 64-bit 条目）。

---

## 7. 控制寄存器与可观测性（`docs/observability.md`，register map v5）

寄存器为 32-bit，偏移量自 BAR0 起（解码 12 位地址 = 4 KiB；未定义偏移读回 `0xDEADBEEF`）。

### 7.1 核心寄存器

| 偏移 | 名称 | 访问 | 含义 |
|---|---|---|---|
| 0x000        | ID           | RO  | `0x4F545055`（"OTPU"） |
| 0x004        | VERSION      | RO  | `{D[15:0], MCOLS[7:0], LANES[7:0]}` |
| 0x008        | CTRL         | RW  | bit0 RUN，bit1 LOAD，bit2 CLEAR（仅清 per-run 计数器）；RUN 只在两通道均校准后置位 |
| 0x00C        | STATUS       | RO  | bit0 HALTED、bit1 ERROR、bit2 LOADING、bit3 WR_IDLE、bit4 AXI_ERR（粘滞）、bit5 CALIB0、bit6 CALIB1、bit7 RUN、bit8 WAIT_TO、bit9 ECC_DED |
| 0x010        | PROG_ADDR    | RW  | 程序字节地址 |
| 0x014        | PROG_N       | RW  | 程序长度（指令数） |
| 0x018/0x01C  | CYCLES lo/hi | RO  | 本次/上次 run 的周期数 |
| 0x020        | ICOUNT       | RO  | run 中已退休的指令数 |
| 0x024..0x034 | B_RD / B_WR / A_RD / SW_WR / B_STALL | RO | 各端口请求数 / 阻塞周期 |
| 0x03C        | REGMAP       | RO  | 寄存器图版本（5） |
| 0x040        | CAPS         | RO  | 能力位图（见 §7.2） |
| 0x044        | CORE_KHZ     | RO  | 加速器时钟（kHz） |
| 0x048        | BUILD_ID     | RO  | 构建参数（commit 前 8 位十六进制） |
| 0x04C        | TEMP         | RO  | bit31 有效，`[11:0]` XADC 温度码 |
| 0x050        | SNAP         | W/R | 写：一次性锁存所有自由运行计数器到影子；读：快照次数 |
| 0x054        | DDR_MTS      | RO  | 构建参数：内存数据率（MT/s） |
| 0x058        | ACT_ROWS     | RO  | 构建参数：ACT RAM 行数 |
| 0x05C        | CAPS2        | RO  | bit0 GATHER |
| 0x060 + 4k   | ARG0..ARG7   | R/W | run 参数 → `R8..R15`（复位 0，跨 run 保持） |
| 0x080        | CFG_SLICES   | RO  | `S` |
| 0x084        | CFG_TMEM     | RO  | 每 slice TMEM 字数 |
| 0x088        | CFG_IMEM     | RO  | 每 slice IMEM 字数（每指令 8） |
| 0x08C        | CFG_ACT      | RO  | ACT RAM 块数 |
| 0x090        | CFG_DRAM     | RO  | `[7:0]` log2(每 slice DRAM 字节)，`[15:8]` 每 slice 通道数，`[23:16]` log2(每通道字节) |
| 0x094        | CFG_UARCH    | RO  | `[3:0]` MXU_IMPL，`[7:4]` TMEM_IMPL，`[15:8]` VPU_CL，`[23:16]` ULANES，`[24]` SEQ_WC |
| 0x098        | CFG_PLATFORM | RO  | 平台 ID（1 = YPCB-00338，2 = BCU1525，256+ = ASIC） |
| 0x09C        | CFG_HASH     | RO  | 由 `opentpu.target.arch_hash` 算出的配置哈希 |

### 7.2 `CAPS`（0x040）位定义

| bit | 含义 |
|---|---|
|     0 | 存在 trace 缓冲 |
|     1 | 存在温度传感器 |
|     2 | 存在 I2C 引脚 |
|     3 | 存在 `DDR_MTS` |
|     4 | MXU 支持 4-bit 权重 |
|     5 | 列复用（`MM PAIR` / `QACT DUP`） |
|     6 | `DSTEP` |
|     7 | `CHASH`（哈希通道交织） |
| 15: 8 | log2(trace 深度) |
| 23:16 | log2(P/Q 窗口周期数) |
|    24 | 存在 `ACT_ROWS` |
|    25 | 存在 run 参数 `ARG0..7` |
|    26 | `STREAM` 硬件子集 |
|    29 | **MX 数值**（MM 精确累加 + 2 的幂块标度；QACT/QST 行标度与偏移） |
|    31 | `WAITW`（DMA 等待主机写入的字） |

`CAPS2` bit0 = GATHER（`S>1` 必置；单 slice 且 `COLL_GATHER=0` 时只跑 `BAR`）。

### 7.3 自由运行计数器（0x100 起，64-bit，`SNAP` 同拍锁存）

| 偏移 | 计数器 | 统计 |
|---|---|---|
| 0x100 | UPTIME     | 一直计数（复位后周期） |
| 0x108 | RUNNING    | RUN 且未 HALTED |
| 0x110 | MXU_BUSY   | MXU 有在途指令 |
| 0x118 | MXU_MAC    | MXU 消耗一个权重 chunk（一次 D×MCOLS 乘加步） |
| 0x120 | VPU_BUSY   | VPU 有在途指令 |
| 0x128 | QNT_BUSY   | quantizer 有在途指令 |
| 0x130 | DMA_BUSY   | DMA 有在途指令 |
| 0x138 | TMEM_DENY  | 有单元申请 TMEM 但未获授权 |
| 0x140 | DRAM_RD    | 64-byte beat 读事件 |
| 0x148 | DRAM_WR    | 64-byte beat 写事件 |
| 0x150 | DRAM_WAIT  | DRAM 请求未被接受 |
| 0x158 | INSTR      | 退休指令数 |
| 0x160 | MXU_STARVE | MXU 正在流式取权重但 FIFO 为空 |

### 7.4 Trace 缓冲（0x200 起）

- `TRACE_CTRL`(0x200)：bit0 ENABLE、bit1 CLEAR、bit2 STOP_WHEN_FULL、bit3 BUSY；
- `TRACE_COUNT`(0x204)、`TRACE_DROP`(0x208)、`TRACE_ADDR`(0x20C)、`TRACE_LO/HI`(0x210/0x214)；
- 64-bit 记录，`[63:60]` 为类型（1 D、2 S、3 G、4 E、5 U、6 P、7 Q、8 H、9 O、10 R、11 V）；
  同一周期内按 `G, E, S, D, U, H, P, Q` 的固定顺序。板卡深度 16384。

### 7.5 停止一次 run（Host 协议）

1. 写 `CTRL = 0`（core 进复位）；
2. 轮询 `STATUS` 直到 `WR_IDLE`（bit3）为 1（被停 run 的写已全部进入 DDR3 控制器）；
3. 之后才可写 DRAM / LOAD / RUN。

---

## 8. 板卡接口与主机协议（YPCB-00338）

- 通过 Xilinx **XDMA** 桥：`/dev/xdma0_h2c_0`、`/dev/xdma0_c2h_0` 为内存通道（文件偏移 =
  AXI 地址），`/dev/xdma0_user` 为 BAR0（控制寄存器）。
- 通道：`BASE = (0x0000_0000, 0x8000_0000)`，每通道 2 GiB；逻辑地址按 **64-byte beat** 交织：
  逻辑 beat `b` 属于 chunk `m = b//2`，通道 `c = b % 2`（`CHASH` 时为 `c ^ parity(m)`）。
- 单 slice 逻辑 DRAM = 2 通道 × 2 GiB = 4 GiB。

主机一次运行的典型步骤：

1. 取得设备独占锁（`/tmp/otpu/<dev>.lock`，flock），清理上一次遗留的运行（quiesce）；
2. 读 `ID` / `VERSION` / `STATUS` / `CAPS` / `CFG_*`（`device_config` 据此构造 `Config`）；
3. 写入 DRAM 镜像（权重、激活区、KV cache、程序）；
4. 写 `PROG_ADDR` / `PROG_N`，写 `CTRL = CTRL_LOAD`；
5. 写 `ARG0..ARG7`（如需）；
6. 写 `CTRL = CTRL_RUN`；
7. 轮询 `STATUS` 的 `HALTED`；再等 `WR_IDLE`；
8. 读结果（TMEM→DRAM 已由程序写回）；读计数器 / trace。

- 若 bitstream 支持（`CAPS bit25`）参数由 `ARG0..7` 传入；resident decode 用同一程序配合不同
  参数，减少程序上传。
- 流式 logits（`BoardBackend.start(stream=...)`）在 run 进行中分段读取 LM head 输出；host 轮询
  `STATUS` / `ICOUNT`。
- 主机与卡之间还通过 DRAM 中的信箱字（`WAITW`）同步（MoE 专家流式等）。

---

## 9. 编译器与软件栈的契约

- 编译器读 `opentpu.isasim.Config`（由 target 推导），**不假定板卡尺寸**：TMEM、IMEM、ACT RAM、
  DRAM 容量、`D` 均由 Config 决定。
- **Bank-aware stride**：MXU 的 M 个输出地址为 `out + j*row_stride`，编译器给行步长取奇数使它们
  落在不同 TMEM bank；RTL 对 bank 冲突报致命错误。
- 多 slice：`ol.program_id()` / `ol.num_programs()` 为编译期常量；权重按行分片
  （`Weight(array, shard=0)`），`ol.all_gather` 沿最后一维拼接。
- 地址用 `Affine` 表达（常量 + 硬件循环变量 + 运行时参数）；运行时参数即 `ARG0..7`。

---

## 10. 验证与一致性

| 层次 | 方式 |
|---|---|
| 数值语义       | `opentpu/fp32.py` 与 `tests/test_fp.py`（fp32 舍入、FTZ、特殊函数） |
| kernel 对 RTL | `tests/test_rtl.py`：同一 kernel 编译后交 ISA 模拟器与 RTL 模拟器，逐字节比较 DRAM/TMEM |
| 设备对 golden  | `tools/validate.py`：Hugging Face CPU golden（含 openTPU 量化）对 ISA / RTL / 板卡 |
| 板卡验收       | `tools/qual/qual.sh`：self-test、内存、带宽、decode、长上下文、WAITW、ECC、PCIe DMA 等 |
| 板卡模型       | `sim/verilator/tb_board.sv`，同一协议跑在 Verilator 上 |

---

## 11. 与其它 target 的关系

- 一个 target 一个 `targets/<name>.toml`；`opentpu/target.py` 从它推导 RTL 参数、Vivado 泛型、
  仿真器 Config 与主机预期。
- 支持变体：`NAME:VARIANT`（如 `ypcb-00338:m8`），每个变体有独立 `CFG_HASH`。
- 已知 target：`ypcb-00338`（生产）、`bcu1525`（Virtex UltraScale+ VU9P，4 × DDR4）、
  ASIC（NanGate45 + OpenROAD）。

---

## 12. 参考出处

| 章节 | 来源 |
|---|---|
| §1 机器模型 / 参数 | `docs/isa.md` 开头、`targets/ypcb-00338.toml`、`rtl/top/otpu_slice.sv` 头部参数 |
| §2 存储层次       | `docs/isa.md`（Machine model）、`docs/compiler.md`（Bank-aware strides） |
| §3 执行模型       | `docs/isa.md`、`docs/scoreboard.md`、`docs/seq_vpu.md` |
| §4 数值规范       | `docs/isa.md`（Arithmetic fp32 / Sums / Quantization） |
| §5 量化          | `docs/isa.md`、`docs/quant.md`、`docs/mx_mxu.md` |
| §6 指令集         | `docs/isa.md`（Encoding、各指令小节） |
| §7 寄存器 / 计数器 / trace | `docs/observability.md` |
| §8 板卡接口       | `docs/board.md`、`opentpu/host/board.py` |
| §9 编译器契约     | `docs/compiler.md` |
| §10 验证         | `docs/isa.md`、`tools/validate.py`、`docs/status.md` |
| §11 多 target    | `docs/targets.md`、`targets/*.toml` |
