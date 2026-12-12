# `otpu_mem_ch` 时钟域跨越与数据路径

本文记录板级内存桥 `otpu_mem_ch` 的时钟域、CDC FIFO、AXI 到 native beat 的转换、读写返回路径及相关信号。

## 1. 模块边界与时钟域

YPCB-00338 的板级路径由 `otpu_native_sys` 连接：
`otpu_board` 提供加速器的 native 内存接口 `n_*`；
XDMA 的 AXI 主接口先经过 `otpu_dma_split`，再分别送入每个通道的 `otpu_mem_ch`；
`otpu_mem_ch` 的控制器端接 LiteDRAM 的 native 端口。

```text
                               ┌─────────────────────────────────────┐
                               │            otpu_native_sys          │
                               │                                     │
       otpu_board (clk) ─n_*──>│ otpu_mem_ch（异步&仲裁）              │──c_*──> LiteDRAM (uclk)
                               │     ↑                               │
PCIe─> XDMA AXI ─dma_split─────┴─────┘                               │
                  (xclk, m_*)  |    xclk                    uclk     │
                               └─────────────────────────────────────┘
```

三类时钟域：

| 时钟 | 所属逻辑 | 主要接口/信号 |
|---|---|---|
| `clk`  | openTPU 核心/加速器侧      | `n_*` native 命令、写数据和读返回；对应 `otpu_board` 与 `otpu_native_dram` |
| `xclk` | XDMA AXI DMA 侧          | `x_aw*`、`x_w*`、`x_b*`、`x_ar*`、`x_r*` |
| `uclk` | LiteDRAM 控制器 native 端 | `c_cmd_*`、`c_wdata_*`、`c_rdata_*` |

**结论**：AXI DMA 与 `uclk` 内存控制器之间的数据面 CDC 在 `otpu_mem_ch`；
加速器 native 接口到 `uclk` 的 CDC 也在 `otpu_mem_ch`，加速器直接通过 LiteDRAM 与 DDR 交互。
`otpu_board` 仅运行在核心时钟域并提供 `n_*`。两路 master 在 `otpu_mem_ch` 的 `uclk` 域仲裁并共享内存控制器。

源码入口：
[`otpu_native_sys.sv`](../rtl/boards/ypcb-00338/otpu_native_sys.sv)、
[`otpu_board.sv`](../rtl/shell/otpu_board.sv)、
[`otpu_mem_ch.sv`](../rtl/shell/otpu_mem_ch.sv)。

## 2. CDC FIFO 一览

`otpu_mem_ch` 使用 [`otpu_afifo`](../rtl/shell/otpu_afifo.sv) 作为异步 FIFO。
其读写指针使用 Gray 编码；读指针同步到写时钟域、写指针同步到读时钟域，各经过两级 `ASYNC_REG` 触发器。
数据保存在 FIFO 存储阵列中，跨域的是受同步指针控制的数据队列，不是对每一位数据独立放置同步器。

| 实例 | 写入时钟 -> 读取时钟 | 数据内容 | 默认深度 | 作用 |
|---|---|---|---:|---|
| `u_aq` |  `clk` -> `uclk` | accelerator command `{write, beat_addr}`，26 bit        | 32            | 加速器命令队列 |
| `u_ad` |  `clk` -> `uclk` | accelerator write `{partial, byte_mask, data}`，577 bit | 32            | 加速器写数据/掩码队列 |
| `u_ar` | `uclk` -> `clk`  | 512-bit read beat                                       | `ARD`，默认 64 | 加速器读返回队列，按预留 slot 写入并按序读出 |
| `u_xq` | `xclk` -> `uclk` | XDMA command `{write, beat_addr}`，26 bit               | `XQD`，默认 32 | XDMA 命令队列 |
| `u_xd` | `xclk` -> `uclk` | XDMA write `{partial, byte_mask, data}`，577 bit        | `XQD`，默认 32 | XDMA 写数据/掩码队列 |
| `u_xr` | `uclk` -> `xclk` | 512-bit read beat                                       | `XRD`，默认 16 | XDMA 读返回队列，按预留 slot 写入并按序读出 |

`u_xq` 和 `u_xd` 启用 `RWR=1`，其 `wready` 为寄存输出以限制 XDMA 侧 FIFO 写使能的时序起点。
`u_ar` 和 `u_xr` 启用 `OOO=1`：不同 controller port 的读请求可以先后返回，数据写入各自已预留的 slot；
FIFO 的提交指针只在下一个连续 slot 已写好后前进，因此 master 观察到的仍是命令顺序。

另有同一时钟域的同步 FIFO（`otpu_sfifo`），用于 `xclk` 域 AXI 元数据队列、
`uclk` 域 controller 输出命令/写数据队列和读标签队列；这些不是时钟域跨越 FIFO。

## 3. 加速器 native 路径（`clk` <-> `uclk`）

### 3.1 命令和写入

1. `n_cvalid/n_cready` 握手命令；命令数据为 `n_cwe`、`n_caddr`。`n_caddr` 指向 64-byte beat。
2. 接收条件为 `n_cready = !a_crst && aq_wr`，握手后 `aq_wv` 写入 `u_aq`，跨到 `uclk` 后由 `aq_rv/aq_rd` 提供给仲裁器。
3. 写命令对应一个 512-bit beat。`n_wvalid/n_wready` 握手后，`ad_wv` 写入 `u_ad`；
   `ad_wd = {~&n_wmask, n_wmask, n_wdata}`。首字段标记该 beat 是否为部分写。
4. 在 `uclk` 域，命令和写数据必须同时可用：写命令的 head 可用条件是 `aq_rv && ad_rv`。
   命令进入相应端口的命令队列时，写数据/掩码也进入该端口的写数据队列。
5. 读数据由 controller 端返回后写入 `u_ar`，跨回 `clk`。
   加速器接口没有读数据反压：`ar_rr=1`，`n_rvalid` 与 `n_rdata` 在 `clk` 域寄存输出，按读命令顺序交付。

### 3.2 关键 native 信号

| 信号 | 作用 |
|---|---|
| `n_cvalid`, `n_cready`                       | native 命令 valid/ready；命令被接收后进入 `u_aq` |
| `n_cwe`, `n_caddr`                           | 命令读写方向和 64-byte beat 地址 |
| `n_wvalid`, `n_wready`, `n_wdata`, `n_wmask` | native 写 beat 及 byte mask；分别进入 `u_ad` |
| `n_rvalid`, `n_rdata`                        | 从 `u_ar` 返回的读 beat |
| `n_wdone`                                    | 控制器已接受的 accelerator 写命令计数，按 16 bit 回绕；不是物理 DRAM 持久化完成通知 |
| `n_err`                                      | controller 返回数据违反桥接契约时置位的 sticky 状态 |

## 4. XDMA AXI 路径（`xclk` <-> `uclk`）

`otpu_mem_ch` 不把完整 AXI 通道直接逐通道塞进异步 FIFO。
它先在 `xclk` 域接收 AXI burst，将其转成每个 64-byte beat 的 native 命令和写数据，再通过 `u_xq/u_xd` 跨到 `uclk`。
AXI ID、burst 长度和 lane 等响应元数据留在 `xclk` 域的同步队列中。

### 4.1 AXI 写入（AW/W -> memory -> B）

1. `x_awvalid/x_awready` 握手时，`u_xwi` 保存首 beat 地址及其 16-byte lane，`u_xbq` 保存 `{AWID, 64-byte beat count - 1}`。
   `x_awn` 将 128-bit AXI beat 数和起始 lane 换算成该 burst 涉及的 64-byte beat 数。
2. `x_wvalid/x_wready` 在 `xclk` 域接收 128-bit W beat。`x_wbuf/x_wstb` 组合一个 512-bit beat 和对应的 64-bit byte mask；
   收齐 lane 或遇到 `x_wlast` 时，形成一个 native beat。
3. 每个已完成的 64-byte 写 beat 产生一个 `xq_wv/xq_wd` command 和 `xd_wv/xd_wd` data entry。
   两者分别进入 `u_xq/u_xd`，在 `uclk` 域与 accelerator 命令一起仲裁。
4. 端口命令被 controller 接受时，`opw_x[p]` 更新该端口的 XDMA 写接受计数。
   每端口的计数 Gray 编码后同步到 `xclk`，解码成 `x_wb`；两端口计数相加形成 `x_wacc_c`。
5. 只有 burst 的 `WLAST` 已接收，且累计被 controller 接受的 beat 数覆盖该 burst 时，才允许 `x_bvalid`。
   `x_bid` 从 `u_xbq` 取回，`x_bresp` 为 OKAY。计数表示命令已被 controller 接受，并不表示外部 DRAM 已经达到某种更强的持久化语义。

### 4.2 AXI 读取（AR -> memory -> R）

1. `x_arvalid/x_arready` 握手时，`u_xai` 保存起始 64-byte beat 和 beat 数，`u_xrq` 保存 `{ARID, ARLEN, 起始 lane}`。
2. XDMA 读请求转换为逐个 64-byte beat 的 `xq` command，经过 `u_xq` 进入 `uclk`。
   发出读命令时，桥接器按 master 维护读 slot，并在该命令所属端口的 `u_tag` 中写入 `{RMW 标记, master 标记, slot}`。
3. controller 的读数据按端口命令顺序返回。`c_rdata_valid` 指明是哪一个端口返回；`tg_rd` 给出对应的 owner/slot。
   正常 XDMA 读数据写入 `u_xr` 的 `xr_slot`，随后跨回 `xclk`。
4. 在 `xclk` 域，`u_xrq` 提供 ID、长度和起始 lane；`x_rlane` 从 512-bit beat 选出 128-bit lane，形成 `x_rdata`。
   `x_rvalid = xr_rv && xrq_rv`，遵循 AXI `x_rready`；beat FIFO 和 burst 元数据队列在各自最后一次消费时前进。
5. `x_rresp` 为 OKAY。XDMA 的 AXI beat 约束和地址换算假设见模块注释：该实现针对 128-bit、16-byte beat 的 INCR burst；窄 burst 不支持。

### 4.3 XDMA 域内的元数据队列

下列 FIFO 时钟都是 `xclk`，负责暂存 AXI burst 的上下文，不是 CDC FIFO：

| 实例 | 内容 | 用途 |
|---|---|---|
| `u_xai` | `{beat_count - 1, start_64B_beat}` | 读地址转换后的逐 beat 命令生成 |
| `u_xwi` | `{start_lane, start_64B_beat}`     | 写地址与写数据 lane 打包 |
| `u_xrq` | `{ARID, ARLEN, start_lane}`        | R 通道恢复 ID、长度及起始 lane |
| `u_xbq` | `{AWID, 64B_beat_count - 1}`       | B 通道恢复 ID，并判断整笔写 burst 是否可响应 |

## 5. `uclk` 控制器侧：仲裁、端口及读返回路由

### 5.1 双端口分配和仲裁

`otpu_mem_ch` 每通道连接两个 native controller port。
地址 `addr[7]`（beat 地址 bit 7）选择端口 `tp`，用于按 bank parity 分配命令。
每个 master 的 command FIFO 保持顺序；仲裁器在加速器和 XDMA 之间切换，写命令只有在对应写数据可用时才发出。
默认 `RUN=32` 限制连续服务倾向；XDMA 的 `XT=256` 和 `XB=24` 用于批量等待/成批服务，`XT=0` 时禁用等待策略。

各端口的输出结构：

- `u_oq`：同步 command FIFO，后接 `oc` 命令寄存器，驱动 `c_cmd_valid/cmd_we/cmd_addr`。
- `u_of`：同步 512-bit 写数据 FIFO，驱动 `c_wdata_valid/c_wdata_data`。
          `c_wdata_we` 固定全 1，因为部分 beat 已在桥内 read-modify-write 转为整 beat 写入。
- `u_tag`：同步读标签 FIFO；每个 port 依据自身 command 顺序保存后续读返回的 owner、slot 和 RMW 标记。

Controller 侧契约要求：读数据在各 port 的命令顺序中返回，一次至多一个 port 返回；
数据总线共用，port 1 返回时数据也出现在 `c_rdata_data[0]`。桥接器用 `c_rdata_valid` 选择标签并检查违约。

### 5.2 读 slot 和 credits

`a_pend/x_pend` 记录已发出、尚未提交到对应读返回 FIFO 的读数量；`ar_used/xr_used` 反映异步 FIFO 当前占用量。
`a_rok/x_rok` 根据 `pend + used` 预留空间，防止 FIFO 被在途读填满。
每次实际读命令分配 `a_seq/x_seq` slot；返回数据可以按 slot 写入 `u_ar/u_xr`，FIFO 仅在连续 slot 齐备后向 master 有序提交。

### 5.3 部分写的 read-modify-write

`wd` 中的 `partial` 标记（`part/rmw`）表示该 64-byte beat 有未写字节。
由于 controller 路径按整 beat 写，桥接器会先向同一端口发出读，命令和原写数据暂留在 master FIFO head；
读数据返回后，`of_wd` 用旧 beat 填充未写的 byte lane，再写出完整 512-bit beat。
`rm_busy/rm_x` 锁定该操作及其 owner，期间仲裁器不放行其他命令，确保该 beat 的读改写顺序。

## 6. 关键内部信号速查

| 信号 | 所属/含义 |
|---|---|
| `aq_*`, `ad_*`                                    | accelerator command 与 write-data async FIFO 的写/读 valid、ready、data |
| `xq_*`, `xd_*`                                    | XDMA command 与 write-data async FIFO 的写/读 valid、ready、data |
| `ar_*`, `xr_*`                                    | 两个 read-data async FIFO；`*_slot` 指定 OOO 写入位置，`*_cmt` 表示 slot 已按序提交 |
| `a_hold/x_hold`                                   | `uclk` 域对各 master 的隔离/清理 hold；等待其在途读、RMW 及输出命令收敛 |
| `a_req/x_req`                                     | master 域提出的 reset request，保持到 hold 往返同步完成 |
| `a_crst/x_crst`                                   | accelerator/XDMA master 侧桥接逻辑 reset |
| `a_ok/x_ok`                                       | 对应 master 的 head 命令可执行（写还要求 head data 可用；读要求有 read credit） |
| `pick_x`, `sel_x`, `go`                           | 仲裁选择、当前 transaction owner、命令进入 controller 输出路径的握手条件 |
| `addr`, `tp`                                      | 选中命令地址与 port 选择；`tp = addr[7]` |
| `a_rgo/x_rgo`                                     | 被仲裁并实际发出的 accelerator/XDMA 读命令，用于 in-flight/slot 记账 |
| `a_rok/x_rok`, `a_pend/x_pend`, `ar_used/xr_used` | 读返回 FIFO 的空间预留和在途读计数 |
| `rm_busy/rm_x`                                    | read-modify-write 正在执行及其所属 master |
| `rv/rp/rdat/rtag`                                 | controller 返回有效、返回 port、读数据和该 port head tag |
| `opop[p]`                                         | port `p` 的输出 command 被 controller `c_cmd_ready[p]` 接受 |
| `opw_a/opw_x`                                     | 按 master 统计被 controller 接受的写命令，用于 `n_wdone` 和 AXI B 响应计数 |
| `a_wacc_g/x_wacc_g`                               | per-port 写接受计数的 Gray 编码；同步到相应 master 时钟后解码为 `a_wb/x_wb` |
| `c_err/e_s1/e_s2/n_err`                           | `uclk` 域检测 controller 返回数据违约，sticky error 两级同步到 `clk` |

AXI 接口信号 `x_aw*`、`x_w*`、`x_b*`、`x_ar*`、`x_r*` 分别遵循对应 AXI 通道的 valid/ready 语义；
地址/长度/ID 的暂存与 16-byte/64-byte beat 转换发生在 `xclk` 域，只有转换后的 native command/write-data 和读数据本体通过异步 FIFO 跨域。

## 7. 复位和错误状态跨域

复位路径也由 `otpu_mem_ch` 管理：`urst` 在 `uclk` 域寄存成 `urq`；`rst` 和 `xrst` 各自进入 accelerator/XDMA master reset/hold 握手。
`a_req/x_req` 在本地域发起请求，`a_rs1/a_rs2`、`x_rs1/x_rs2` 把 request 同步到 `uclk`；
`a_hold/x_hold` 保持桥接器停顿，直到规定的延时及在途读、RMW、输出命令排空。
`a_hs1/a_hs2`、`x_hs1/x_hs2` 再把 hold 同步回各自 master 时钟，生成 `a_crst/x_crst`。

每个异步 FIFO 的两侧 reset 分别接 hold 或同步回来的 hold。这样可避免一侧在另一侧仍运行时单独清零 FIFO 指针。
XDMA reset 可独立清理 XDMA 路径，不需要重置 accelerator master 或整个内存控制器；controller reset 则影响该通道的两个 master 路径。

错误状态 `c_err` 在 `uclk` 域检测“两个 port 同时返回”或“无 outstanding tag 却有读返回”，并保持置位到 controller reset。
`e_s1/e_s2` 将状态同步到 `clk`，输出为 `n_err`；板级 `otpu_board` 汇总 `n_err` 到状态寄存器。该错误标志跨域，不是数据通路。

## 8. 约束与检查点

- CDC 同步寄存器标记 `ASYNC_REG`；Gray 编码写接受计数的位间 skew 也需要约束。
- YPCB-00338 的跨域约束位于 [`otpu_mem_ch.tcl`](../boards/ypcb-00338/constraints/otpu_mem_ch.tcl)，需与本模块的时钟关系一起检查。
- 仿真断言检查 controller 返回数据的 port/tag 契约、读 slot credit、RMW 状态、reset hold 结束时的未完成命令，以及 XDMA B 响应计数不能超前。
- `otpu_board` 中的 `calib`、`ded`、温度和 I2C 输入也有各自的状态同步器；它们与本篇的 `otpu_mem_ch` 内存数据 CDC 是不同路径。

## 9. 相关源码

- [`rtl/shell/otpu_mem_ch.sv`](../rtl/shell/otpu_mem_ch.sv)：桥接、AXI beat 转换、仲裁、复位与读写返回路由。
- [`rtl/shell/otpu_afifo.sv`](../rtl/shell/otpu_afifo.sv)：异步 FIFO 的 Gray 指针、同步器和 OOO slot 提交。
- [`rtl/boards/ypcb-00338/otpu_native_sys.sv`](../rtl/boards/ypcb-00338/otpu_native_sys.sv)：`otpu_board`、`otpu_dma_split`、`otpu_mem_ch` 和 controller 的连接。
- [`rtl/shell/otpu_board.sv`](../rtl/shell/otpu_board.sv)：核心时钟域的加速器/控制模块，以及状态输入同步。
- [`boards/ypcb-00338/constraints/otpu_mem_ch.tcl`](../boards/ypcb-00338/constraints/otpu_mem_ch.tcl)：CDC 时序约束。
