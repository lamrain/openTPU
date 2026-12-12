# openTPU MXU 模块详解

本文以当前生产 RTL [`rtl/mxu/otpu_mxu.sv`](../rtl/mxu/otpu_mxu.sv#L1) 为准，
结合 [`docs/isa.md`](../docs/isa.md#L179)、[`docs/mx_mxu.md`](../docs/mx_mxu.md#L1154)
和 [`docs/mxu_systolic.md`](../docs/mxu_systolic.md#L1) 说明 `otpu_mxu`。
后两份文档也包含历史设计或实验，不能把其中旧版的 `otpu_colend`、每列独立浮点 
epilogue、pumped DSP 等描述直接等同于当前生产 RTL。

## 1. 模块定位

`otpu_mxu` 是单个 slice 内执行 `MM` 指令的矩阵计算单元，实例化在
[`otpu_slice`](../rtl/top/otpu_slice.sv#L497) 中。
它把 ACT RAM 中的量化激活与 DRAM 中的量化权重相乘、累加并缩放，将 fp32 结果写入 TMEM。
激活的量化由上游 QACT/`otpu_quant` 完成；指令发射及跨单元依赖由 slice/sequencer 管理。

下文用 `j` 表示激活行、`n` 表示权重行/输出列、`k` 表示沿归约维度的 block。
一次 `MM` 的逻辑计算是：对 `M` 行激活和 `N` 行权重，计算每一对行的点积；
结果地址为 `out + j * ors + n`，每个点积由 `KB` 个长度为 `D` 的 block 组成。
这里的“阵列列”对应并行处理的激活行 `j`，不应与输出矩阵的列 `n` 混淆。

```text
                              slice / sequencer
                       start、go、cmd、rdy、done
                                   |
                                   v
                  +-------------------------------------+
                  |              otpu_mxu               |
DRAM port B ------>  chunk FIFO ----> 解码 / 权重 skew   |
                  |                         |           |
ACT RAM ---------->  激活 / scale ----> PE 脉动阵列       |
                  |                         |           |
DRAM port A ------>  tag + scale FIFO --> shift + 列末端 |
                  |                         |           |
                  |       deskew / PAIR 相加             |
                  |              ↓                      |
                  |       整数 result FIFO               |
                  |              ↓                      |
                  |       E 条共享 epilogue lane         |
                  |              ↓                      |
                  |       ACC / ASCALE / RMAX           |
                  +--------------|----------------------+
                                 v
                              TMEM 读写
```

整体结构和存储接口：[`otpu_mxu.sv`](../rtl/mxu/otpu_mxu.sv#L1)；
MM 的正式语义和合法性约束以 [`isa.md`](../docs/isa.md#L179) 为准。

## 2. 参数与接口

| 参数 | 含义 | 当前 RTL 约束或说明 |
|---|---|---|
| `D`     | 每个 block 的元素数；int8 权重 chunk 为 `D` 字节 | `D` 为 16 的倍数；链分组还需满足代码中的整除约束 |
| `MCOLS` | 并行阵列列数，即一次物理 pass 的激活行数           | `M` 可超过 `MCOLS`，通过 replay 分组执行 |
| `ROWS`  | ACT RAM 可供一条命令使用的行数                   | `MCOLS <= ROWS <= 255` |
| `DEPTH` | 权重 chunk、scale FIFO 的深度                  | 一行 chunk 必须能够进入 FIFO，才能保证行内不停顿 |
| `LANES` | TMEM 接口并行 lane 数                          | 共享 epilogue lane 数不能超过它 |
| `IMPL`  | 点积实现选择                                   | 当前生产 RTL 只接受 `2`，即脉动阵列 |
| `CL`    | 每条 PE cascade 链的上限                       | `CLS = min(CL, D/8)`，`CPG = (D/8)/CLS`，`CPG` 最多为 2 |
| `E`     | 共享 epilogue lane 数                         | `0` 时默认约为 `MCOLS/2`，至少为 1；超过 `MCOLS` 时截断 |

参数、派生常量和断言：[`otpu_mxu.sv`](../rtl/mxu/otpu_mxu.sv#L45)。
例如 [`targets/ypcb-00338.toml`](../targets/ypcb-00338.toml#L12) 
默认 m4 配置为 `D=128`、`MCOLS=4`、`ROWS=16`、`DEPTH=1024`、`CL=16`、`E=4`；
这是板卡配置，不是模块的 SystemVerilog 默认参数。

| 接口 | 作用 |
|---|---|
| `start` / `rdy` | slice 在 `rdy` 时以 `start` 接受一条 `cmd` |
| `go` / `done`   | `go` 按序释放命令供消费者执行；`done` 表示队首命令完成 |
| ACT RAM         | `act_blk`、`act_blk2`、`act_grp`、`act_ren` 控制读取；`act_data` 和 `act_scale` 返回数据 |
| DRAM A          | 请求/授权与 `a_rvalid`，返回 256 位 scale line |
| DRAM B          | 请求/授权与 `b_rvalid`，返回 `D` 字节的权重 chunk |
| TMEM            | 多 lane 读写；`t_gnt` 控制 drain 及其后流水线推进 |
| profiling       | `computing`、`pf_level`、`pf_starve`、`pf_block` 和完成时的 `pf_uv` |

`start` 是接收和预取，不等于允许点积立即消费；`go` 才释放消费。
权重和 scale 的返回可以独立到达，相关握手和地址逻辑见 [`otpu_mxu.sv`](../rtl/mxu/otpu_mxu.sv#L308)。

## 3. MM 指令和数据布局

`cmd` 的各字段在 slice 发射到 MXU 时已作为命令携带；
下表的地址含义和单位遵循 ISA，其中 `sa/ssa/out` 分别包含相应寄存器基址与指令偏移。

| 字段 | 位置 | 含义 |
|---|---|---|
| `sa`、`ssa`、`out` | `w1`、`w2`、`w3`                 | 权重 DRAM 字节地址、scale DRAM 字节地址、输出 TMEM 字地址 |
| `N`、`KB`、`k0`    | `w4[15:0]`、`[23:16]`、`[31:24]` | 权重行数、归约 block 数、scale 行中起始 block |
| `rs`              | `w5`                             | 权重行的字节 stride |
| `ors`、`M`、`ab`   | `w6[15:0]`、`[23:16]`、`[31:24]` | 输出行的字 stride、激活行数、ACT 起始 block |
| `srs`             | `w7`                             | scale 行的字节 stride |

| flags | 功能 |
|---|---|
| `UNIT` bit 0   | 不读取权重 scale 行，使用 `Sw=1`、`dw=0`、`m=1` |
| `ACC` bit 1    | 新结果累加到 TMEM 中的旧值 |
| `RMAX` bit 2   | 同时求每个输出行跨 `N` 列的最大值 |
| `ASCALE` bit 3 | 对旧值先乘每行因子再加新值；需要 `UNIT` 和 `ACC`，此时 `ssa` 指向 TMEM 因子 |
| `WF` bits 5:4  | `0` int8、`1` int4、`2` FP4 E2M1、`3` NVFP4 |
| `PAIR` bit 6   | 4-bit 时将一个 chunk 的两个 block 分给两组列并行处理 |
| `RSC` bit 7    | scale 行只存 `Sw`，使用 `dw=0`、`m=1`；不能与 NVFP4 同用 |

字段译码和队列项：[`otpu_mxu.sv`](../rtl/mxu/otpu_mxu.sv#L172)。
详细编码、对齐和限制见 [`isa.md`](../docs/isa.md#L179)：
例如 `PAIR` 要求 4-bit、`2*M <= MCOLS`，`RMAX` 和 `ASCALE` 也要求 `M <= MCOLS`。

一个 int8 block 对应一个 `D` 字节 chunk；4-bit 的一个 chunk 包含两个 block，
因此最后一个 chunk 可能只有一半有效。`ACT` 每个元素是 int8，
每个 `(row, block)` 的 64 位 scale 记录为 `{da3, da2, da1, da0, Sa}`。
`Sa` 在一条 MM 使用的同一激活行的各 block 中必须相同，PAIR 的副本亦然。
权重 scale 行及各格式的详细布局见 [`isa.md`](../docs/isa.md#L220)。

## 4. 数值计算：整数累加，再做一次浮点缩放

为方便对应 RTL，以下以阵列的八个 `D/8` 元素组 `g` 表示运算；
普通 int8、int4 和 FP4 的相邻两个组共享一个 `D/4` scale 子块，NVFP4 可按 `D/8` 分组。
令 `a`、`w` 为解码后的整数，`da` 为激活偏移，`dw`、`m` 为权重 scale 参数：

```text
c[j,n,k,g]  = sum_i(a[j,k,i] * w[n,k,i])    // i 属于组 g
sh          = W - dw[n,k,g] - da[j,k,g/2]
B           = sh >= 0 ? (m[n,k,g] << sh) : 0
acc[j,n]    = sum_k sum_g(B * c[j,n,k,g])
y[j,n]      = (i2f48(acc[j,n]) * Sw[n]) * (Sa[j] * 2^-W)
```

`W` 为 int8 的 16、int4/FP4 的 11、NVFP4 的 13。
`acc` 在有效范围内以 48 位有符号整数精确累加；`sh < 0` 的组被舍弃，不做右移近似。
`i2f48` 按 round-to-nearest-even 转 fp32，后续两次乘法采用项目的 fp32/FTZ 语义。
因此“整数累加精确”不等于整个量化矩阵乘与原始 fp32 模型完全相同。
若启用 `ACC` 或 `ASCALE`，后续再按 ISA 对旧 TMEM 值做加法或先乘再加；
具体舍入顺序以 [`isa.md`](../docs/isa.md#L199) 为准。

实现定位：[`bdec` / `bm2`](../rtl/mxu/otpu_mxu.sv#L620) 解码并计算 `B`；
[`otpu_mxce`](../rtl/tech/xilinx7/otpu_tech_dsp.sv#L59) 做列末端整数加权累加；
[`otpu_mx_lane`](../rtl/mxu/otpu_mxu.sv#L1585) 完成整数转浮点和两次缩放。

## 5. 控制和数据流

### 5.1 命令队列与 issuer

[`qent_t` / 队列](../rtl/mxu/otpu_mxu.sv#L172) 有两个项：`h` 是最老命令，
`n` 是下一条；`rdy` 还要求 issuer 不忙。接收时保存地址、长度、flags 和
drain 信息，issuer 遍历权重行和 block，分别从 DRAM B 请求 chunk、从 A 请求
scale line。A 口 scale 的 `Sw` 与 block 信息可共用 32 字节 line；若不能共用，
issuer 会单独发一个 `Sw` 请求。

[`atag_t` / `tg_n`](../rtl/mxu/otpu_mxu.sv#L370) 给 A 口每个在途请求记录格式、
偏移和写入目标；返回 line 经寄存后填入 96 位低半及 64 位高半 scale FIFO。
B 口返回填入 chunk FIFO。两路独立返回，FIFO 容量及在途 tag 限制控制发射。
`UNIT` 不需要读权重 scale；RSC 则只需行 scale。

### 5.2 行级 pop、预取与 replay

[`row_in` / `pop`](../rtl/mxu/otpu_mxu.sv#L308) 确保一行的第一个 block
进入计算前，这一行所需 chunk 和 scale 已经到齐，并且 result FIFO 有足够的
在途空间。随后该行的 block 连续推进；行与行之间可以有无效 bubble。
仿真断言同时检查行不能中途停顿、该行的 chunk 数不超过 `DEPTH`。
这使 PE 阵列的主要流水线可以始终推进，而不必为每级分发全局停顿信号。

当 `M > MCOLS`，`G = ceil(M / MCOLS)`：同一权重行对每个激活行组重复使用。
第一组从 FIFO 读取但不释放；后续组重新读取同一行，最后一组才释放。
这样不必为每组再次从 DRAM 取权重，但每组仍要经过阵列。对应 `cg`、`ck`、
`last_g` 和 FIFO 地址更新，见 [`otpu_mxu.sv`](../rtl/mxu/otpu_mxu.sv#L308)
及 [`pop` 更新](../rtl/mxu/otpu_mxu.sv#L1370)。

`h` 仍负责 drain 和完成时，若它的 chunk 已全部 pop，下一条 `n` 已释放，且
两条命令的 PAIR 状态相同（PAIR 时 `M` 也相同），`pn` 可让下一条提前进入
阵列。`pop_q` 保存当前 pop head，`rows_live` / `rows_p` 区分在途行；这不是
允许所有不同形状的命令任意重叠。见 [`otpu_mxu.sv`](../rtl/mxu/otpu_mxu.sv#L255)
和 [`pn` 切换](../rtl/mxu/otpu_mxu.sv#L1458)。

### 5.3 权重解码、skew 和 PE 阵列

计算从 S0 的 chunk、ACT block 和 scale 开始。`wsel` / `dec4` 将 4-bit
int4 或 E2M1 元素展开成供 PE 使用的 8 位整数；普通 int8 直接选取字节。
E2M1 使用其数值的两倍作为整数，配套 scale 负责还原。见
[`otpu_mxu.sv`](../rtl/mxu/otpu_mxu.sv#L534)。

```text
权重 chunk → wsel / dec4 → wd[i] → 按 i % CLS skew → wc[0][i]
                                                       ↓ 每列一跳
ACT[j][i] ─────── 按 i % CLS + j skew ─────────────→ PE[j][i]
                                                       ↓ PCOUT → PCIN
                                            每条链的末端 → 列末端
```

[`g_wsk` / `g_ask` / `g_p`](../rtl/mxu/otpu_mxu.sv#L728) 用 generate 生成
`MCOLS * D` 个 `otpu_pe` 实例。每条链的长度为 `CLS`，位置
`i % CLS == 0` 是链首，`i % CLS == CLS-1` 是链尾；激活和权重通过 skew
与列间寄存器对齐。链中每个 PE 计算一个有符号乘积并沿 cascade 累加，
不是每个 PE 都代表一个完整矩阵输出。

YPCB 选择 [`xilinx7/otpu_tech_dsp.sv`](../rtl/tech/xilinx7/otpu_tech_dsp.sv#L1)：
一个 `otpu_pe` 使用一个 DSP48E1，`FIRST` 选择不加 PCIN，`LAST` 的 P 不注册，
`WREG` 控制权重输入寄存器；`sel` 选择低/高权重流。generic 和 xilinxus 文件
提供对应技术实现，具体使用哪一个由 filelist 决定。

### 5.4 PAIR 与列末端

非 PAIR 的 4-bit chunk 通常分两次 advance 处理低、高 block。PAIR 只用于
`2*M <= MCOLS` 的 4-bit MM：列 `j` 处理偶数 block，列 `j+M` 处理奇数 block；
ACT 的对应行必须由 QACT DUP 等方式准备为副本。两个列分别整数累加，最后
相加形成一个输出；`KB` 为奇数时高半最后一个 block 被屏蔽。
实现位置：[`act_blk2` / `act_hi`](../rtl/mxu/otpu_mxu.sv#L394)、
[`otpu_pe` 选择](../rtl/mxu/otpu_mxu.sv#L742)、
[`rowi` 相加](../rtl/mxu/otpu_mxu.sv#L791)。

每个物理列的 [`otpu_mxce`](../rtl/mxu/otpu_mxu.sv#L766) 接收八组链尾，
每组乘以 `bm2` 中的 `B`，再跨组及跨 `k` 累加。Xilinx7 实现用八个乘法 DSP
和一个累加 DSP；`CPG=2` 时一个组有两条链，先在列末端合并。其他工艺的
物理资源映射不应直接按 DSP48E1 数量推断。

各列有逐列 skew，因此之后用 `MCOLS-1-j` 周期 deskew 对齐；
`LROW = CLS + MCOLS + 5` 是 RTL 从 S0 到对齐 row sum 的延迟常量，
不是整个 MM 命令的延迟。数据与 `last`、PAIR、`M`、`Sw`、`Sa` 元数据同步。

### 5.5 Result FIFO、共享 epilogue 与 TMEM drain

[`result FIFO`](../rtl/mxu/otpu_mxu.sv#L814) 保存每行的 `MCOLS` 个 48 位整数、
各列的 `Sa'` 和共用的 `Sw`。深度 `RF` 按 `LROW` 选择 32 或 64 行；其三份
LUT RAM 副本服务预读与已写入行的旁路，不是三个独立的输出队列。

[`drain`](../rtl/mxu/otpu_mxu.sv#L861) 从队首每周期选取最多 `E` 个结果。
若目标 TMEM 地址落到相同 bank，会进一步减少 lane 数；RTL 利用
`LANES / gcd(ors, LANES)` 计算连续无冲突的长度，再受 `E` 和剩余结果限制。
每个 [`otpu_mx_lane`](../rtl/mxu/otpu_mxu.sv#L1585) 执行 i2f48、乘 `Sw`、
乘预处理的 `Sa * 2^-W`。结果直接写 TMEM，或进入 ACC/ASCALE 的
读-修改-写流水线；RMAX 额外保存并写每行最大值。
实现位置：[`g_lane`](../rtl/mxu/otpu_mxu.sv#L959)、
[`ACC / ASCALE`](../rtl/mxu/otpu_mxu.sv#L1012)、
[`RMAX`](../rtl/mxu/otpu_mxu.sv#L1056)、
[`TMEM 请求`](../rtl/mxu/otpu_mxu.sv#L1150)。

与始终前进的阵列不同，drain/epilogue 由 `t_gnt` 推进；无 grant 时相关状态
保持。result FIFO 和在途行计数把两侧解耦，容量接近耗尽时会阻止新行进入。
`done` 不只是最后一个输入 pop：还需等相关行和流水线 drain 完成，以及
启用时 RMAX 写出完成，见 [`c_drained` / `c_fin`](../rtl/mxu/otpu_mxu.sv#L1098)。

## 6. 一个配置示例

以默认 YPCB m4 为例：`D=128`、`MCOLS=4`、`CL=16`、`E=4`，故
`CLS=16`、`CPG=1`，每列有 8 条各 16 个 PE 的链，总计 4 × 128 个 PE。
若 `M=8`、`N=2`、`KB=4` 且权重是 int8：

1. 每个权重行有 4 个 chunk，每个 chunk 为 128 字节。
2. `G=ceil(8/4)=2`：同一行权重依次供激活行 0..3 和 4..7 使用；
   第二组重读 FIFO，不重新请求该权重行。
3. 每次 block advance 的 4 个物理列各进行一个长度 128 的整数点积，
   再由各自列末端按 scale 加权，并跨 4 个 block 累加。
4. 每组产生一行最多 4 个整数结果，进入共享 epilogue；若 TMEM 无 bank 冲突
   且 grant 允许，E=4 最多每周期 drain 4 个结果。
5. 对两行权重重复，最终写出逻辑上的 `8 × 2` 个结果。

这是数据组织示意，不是该命令的实际总周期数；DRAM 授权与返回、行级等待、
流水线填充和排空、命令重叠、TMEM 冲突及其他单元竞争都会影响性能。

## 7. 观察、验证和阅读顺序

`computing = pop` 表示本周期有 block 进入计算；它不是完整的阵列利用率。
`pf_starve` 指有工作但 chunk FIFO 为空，`pf_block` 指有 chunk 但不能 pop；
完成命令后 `pf_uv` 按 `{deny, frz, bp, starve}` 输出统计。
具体条件以 [`统计逻辑`](../rtl/mxu/otpu_mxu.sv#L1194) 为准，不能把四类周期简单视为互斥。
RTL 的 `ifndef SYNTHESIS` 断言检查 FIFO、行内不停顿、对齐和 bank 选择等，只用于仿真，不是额外的综合电路。

建议按以下顺序读代码：

1. [`MM ISA`](../docs/isa.md#L179)：确认维度、单位、格式和合法条件。
2. [`接口和参数`](../rtl/mxu/otpu_mxu.sv#L45) → [`命令队列`](../rtl/mxu/otpu_mxu.sv#L172)。
3. [`issuer / pop / replay`](../rtl/mxu/otpu_mxu.sv#L308) → [`scale 返回`](../rtl/mxu/otpu_mxu.sv#L475)。
4. [`解码和 scale`](../rtl/mxu/otpu_mxu.sv#L534) → [`PE 阵列`](../rtl/mxu/otpu_mxu.sv#L708) → [`列末端`](../rtl/mxu/otpu_mxu.sv#L766)。
5. [`result FIFO`](../rtl/mxu/otpu_mxu.sv#L814) → [`drain`](../rtl/mxu/otpu_mxu.sv#L861) → [`lane`](../rtl/mxu/otpu_mxu.sv#L1585)。

验证应覆盖不同 `WF`、PAIR、奇数 `KB`、replay、UNIT/RSC、ACC/ASCALE/RMAX、
TMEM grant 停顿和 bank 冲突，并与 ISA simulator 的数值语义对照；
现有测试和历史验证记录可从 [`mx_mxu.md`](../docs/mx_mxu.md#L1233) 查起。