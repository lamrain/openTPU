# 已经测试的命令
# RTL tests also need Verilator 5 回归测试
python3 -m pytest -q
# 检查 filelist
pytest -q tests/test_target.py::test_rtl_file_lists_agree
# 检查文件是否读全
pytest -q 'tests/test_rtl.py::test_mlp_rtl[1]' tests/test_board.py::test_program_on_board_model

# 4-bit layers ISA 与 CPU golden 比对
python3 tools/validate.py --model qwen3
python3 tools/validate.py --model lfm2 --wformat fp4 --head-format int8

# 运行 RTL 与 ISA 比对
python3 tools/validate.py --model lfm2 --backend rtl --against isa --tokens 3 "The capital of France is"

# chat on the simulator 基于 ISA 的对话窗口
otpu-chat --model qwen3 --backend isa
otpu-chat --model lfm2  --backend isa

# 异常：MemoryError: model image needs 514 MiB per slice, DRAM_BYTES is 512 MiB
otpu-chat --model lfm2  --backend board-sim
# 太慢
otpu-chat --model qwen3 --backend board-sim

# RTL 检查
cd ~/Workspace/openTPU/boards/ypcb-00338
make lint
# Vivado 生成 bit，Windows 安装 Git bash，Python 3.12.10，numpy，boards/ypcb-00338 目录文件已梳理
make bit

逻辑中断是如何处理的
python 与 SV 边界在哪里，相比 UVM 好处，SV 仅负责哪些地方
core_clk 为 133MHz，xdma_aclk为 250MHz，ld_sys_clk 由 otpu_litedram 内部生成，未知
mvsep 适配未读，bs_roformer 可能更合适

建议把 otpu_slice 当地图，把 otpu_seq 当第一个深入读的模块。

otpu_slice 能先让你看到一个计算 slice 由哪些单元构成，以及它们怎样共享 TMEM、DRAM 和仲裁资源；
但它本身集成逻辑较多，不必一开始逐行啃。接着读 otpu_seq，它把 ISA 指令分发给 DMA、MXU、VPU 等单元，
并用 scoreboard 管理依赖。读懂它，就能形成“程序指令如何变成并行硬件工作”的整体认识。

建议按一条指令链来读：先看 LD 如何经 sequencer 发给 DMA 并搬入 TMEM，
再看 MM 如何由 sequencer 启动 MXU、读取数据并把结果写回，最后看 ST 如何搬出结果。
你已经有 MXU 详解，这样可以把它放回完整执行流程中，而不是再孤立地看计算阵列。

model.to("opentpu") 直接支持最复杂，属于通用框架，先支持torch.conv / linear等算子更简单
PyTorch 和 openTPU 编译器之间的适配层。更具体地说，它负责把 PyTorch 计算图转换成 openTPU 能理解的计算描述
llama.cpp 属于推理框架，可以看作等同 PyTorch
ggml 后端相当于要取代当前软件栈的编译器比较合理
ggml 用软件实现了一堆 kernel，NVIDIA GPU和Apple metal 属于通用处理器，可以执行
llama.cpp 确实有 CANN 后端（ggml-cann），支持 Ascend NPU，对接了自己的算子库即 kernel
