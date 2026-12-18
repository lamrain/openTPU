# 软件栈档次：L0～L3（"让 PyTorch / llama.cpp 用上 openTPU"的四个档次）

**表格 A —— 四个档次**

| 档 | 目标 | 要做什么 | 规模 | 能跑什么 |
|---|---|---|---|---|
| **L0** | 前端能调用 | `opentpu/serve/api.py`（OpenAI 兼容 HTTP） | **0**（已有） | OpenAI 客户端（Open WebUI / Ollama 类） |
| **L1** | 模型级兼容 | 每家族手写 `Spec` + `kernels`（现状） | 每模型 ~1000 行 | 指定模型家族（qwen3 / lfm2 / qwen35 / gemma4 / llama-like） |
| **L2** | 图级兼容（仅 LLM 范围） | Dynamo 抓图 + ~12 个 op 的 lowering + fallback | **3～5 K 行** | 任意 Llama-like 架构 |
| **L3** | 真 device | ATen backend + 分配器 + 数百算子 + autograd | **50 K+ 行** | 任意 PyTorch 代码 |

要点：
- `x.to("opentpu")` 属于 **L3**，不是 L2；L2 不注册任何 device，边界是 CPU tensor（`.cpu()` 一次拷贝）。
- L2 的真正难点不是 lowering，是**认出 attention + KV cache**（HF 的 `DynamicCache` 是 in-place 写，图里没有"KV cache"这个概念）。
- `opentpu/llm/` 的现有代码就是 L1 版：用硬编码代替认图。llama.cpp 的 `src/models/*.cpp` 同理，每个架构一个 `llm_build_xxx`，也不是"直接跑原版代码"。

**表格 B —— 插入 L1.5 之后（本项目的实际需求）**

| 档 | 目标 | 买到什么 | 代价 |
|---|---|---|---|
| L1（现状） | 每家族手写 Spec | 确定性、性能 | 新模型 ~1000 行 |
| **L1.5（本项目需求）** | **自动提取架构描述（ArchSpec）** | **新模型 ~0～50 行** | 2～3 周 / +1200 行 |
| L2 | FX 图 lowering + fallback | 任意架构免适配 | 3～5 K 行，认图脆弱 |
| L3 | `x.to("opentpu")` | 任意 PyTorch 代码 | 50 K+ 行 |

**结论**
- 需求是"方便维护和更新 openTPU 所支持的模型" → 这是**维护性问题**，不是通用性问题。
- 所以目标是 **L1.5**，比 L2 还小一档，**完全不需要 `x.to("opentpu")`**。
- **L2 买的是"通用"，L1.5 买的是"可维护"**；本项目只需要后者。
- L1.5 不碰图、不碰 device、不碰 RTL、不改 kernels，只加一层"架构描述 + 能力表"。
- 起点比想象中好：`qwen3.Spec`（`opentpu/llm/qwen3.py:61`）已经就是 ArchSpec（14 个特征位），
  `from_hf` 里也已有 3 处显式拒绝（sliding window / attention bias / YaRN）。
  改造实质是**把 5 份手写提取合并成 1 份带能力表的探测器**。

---

# L1.5 设计路线：ArchSpec 架构描述层（可分步执行）

**目标**：新增一个模型时代码改动 ≤50 行；并提供 `otpu-check-model`，10 秒内回答"能不能跑、缺什么"。

**硬约束**（违反即回滚）：
1. 不改 RTL
2. 不改 `kernels/` 的数值实现
3. 不改 `Engine` 的数值行为
4. 每个阶段结束时 `pytest` 全绿，且 token/logits **逐位不变**

---

## 1. 现状实测（2026-12-12）

### 1.1 五份重复的 Spec 提取器

| 家族 | 入口 | 文件行数 | 专属字段（不通用） |
|---|---|---|---|
| qwen3      | `qwen3.py:96 from_hf`      | 3349 | `qk_norm qk_smooth nope rotary rope_div rope_scale ctx` |
| lfm2       | `lfm2.py:115 from_hf`      | 1012 | `kinds conv_k moe` |
| qwen35     | `qwen35.py:152 from_hf`    | 2614 | `kinds rope_dim lin_heads lin_dk lin_dv conv_k lin_kheads pair_loop qk_share moe mtp` |
| gemma4     | `gemma4.py:171 from_hf`    | 2004 | `kinds kv_src global_head_dim ple_dim window global_theta global_rot softcap ckpt_layers fit_formats n_kv_global k_eq_v experts top_k expert_ffn k_rows` |
| llama-like | `llama.py:34 spec_from_hf` | 85   | 无（复用 `qwen3.Spec`） |
| minicpmv   | `minicpmv.py:1052 from_hf` | 1337 | 视觉侧（`VisionSpec`，`minicpmv.py:63`） |

> **结论**：字段分歧极大（gemma4 有 20+ 专属字段）。因此 **ArchSpec 不能是扁平大结构**，必须"通用核 + 特征位 + `extra` 字典"。

### 1.2 私有 API 事实上是包级公开 API

| 文件 | 从 `qwen3` 导入 |
|---|---|
| `llama.py:29`   | `Spec` |
| `lfm2.py:57,60` | `OutTokens RunPos RunRows RunWords _formats _inputs _attention _Bump _fake_k _fake_q _fake_w` |
| `qwen35.py:81`  | `ATTN_BLOCK HEAD_CHUNK OutTokens RunPos RunRows RunWords …` |
| `gemma4.py:96`  | `ATTN_BLOCK ATTN_DEPTH RunPos _Bump _lm_head _lm_head_rows _qdesc …` |
| `moe.py` / `mtp.py:47` / `tiled.py:59` / `prefill.py:40` | `Engine RunRows fit_chunk _attention_rows _amask _layers RUN_WORDS` |

> `_attention` / `_lm_head` / `_inputs` / `_amask` / `_layers` 等下划线私有函数被 7 个文件依赖 
    改 `qwen3.py` 一个函数不知道会打坏几个模型**，这是维护困难的根源。

### 1.3 十一处"不支持"的硬拒绝（散落各文件）

| 位置 | 拒绝的东西 | 迁移目标键 |
|---|---|---|
| `qwen3.py:100`   | sliding-window              | `window` |
| `qwen3.py:102`   | attention bias              | `attn_bias` |
| `__init__.py:35` | RoPE 类型非 default/longrope | `rope_scaling` |
| `__init__.py:56` | 未知 `model_type`            | `template` |
| `llama.py:42`    | attn/MLP bias               | `attn_bias` |
| `llama.py:75`    | sliding-window              | `window` |
| `gemma4.py:181`  | per-layer config 覆盖        | `per_layer` |
| `gemma4.py:188`  | global layers 的 KV heads   | `n_kv_global` |
| `gemma4.py:204`  | activation 非 gelu_tanh     | `act` |
| `lfm2.py:132`    | LFM2-MoE 无 expert bias     | `moe_bias` |
| `moe.py:108`     | softmax router `norm=False` | `moe_norm` |

---

## 2. 目标结构：三轴分离

| 轴 | 内容 | 归宿 |
|---|---|---|
| **轴 1 架构描述** | config → `ArchSpec`，"支持吗"                               | `arch.py` + `caps.py` |
| **轴 2 执行原语** | `_attention` / `_lm_head` / `Image` / `RunRows` / `Engine` | `qwen3.py`（共享原语，**保持原名**） |
| **轴 3 模型特有** | LFM2 的 conv、Qwen3.5 的 DeltaNet、Gemma4 的 PLE             | 各家族文件**原地不动** |

### 目录变化

```
改前                              改后
opentpu/llm/                      opentpu/llm/
  __init__.py  (if/elif 分派)       __init__.py   ← 改：按 ArchSpec 匹配模板
  qwen3.py     3349 行（混合）       arch.py       ★新  ~250 行
  llama.py       85 行              caps.py       ★新  ~200 行
  lfm2.py      1012 行              templates.py  ★新  ~80 行
  qwen35.py    2614 行              qwen3.py      ← 保持原名（共享原语 + Qwen3）
  gemma4.py    2004 行              llama.py / lfm2.py / qwen35.py / gemma4.py
  minicpmv.py  1337 行              moe.py / mtp.py / tiled.py / prefill.py
  moe.py       1298 行              batch.py / generate.py
  mtp.py / tiled.py / prefill.py    formats.py / snapshot.py
tools/
  check_model.py ─────────────────  check_model.py  ★新  ~200 行
docs/
  arch.md ───────────────────────── arch.md         ★新  ~150 行
tests/
  test_arch.py  ★新
  test_caps.py  ★新
```

---

## 3. 新增文件（5 个）

| 路径 | 职责 | 估计行数 | 验收 |
|---|---|---|---|
| `opentpu/llm/arch.py`      | `ArchSpec`；config 的唯一读者 | 376（已实现） | `to_spec()` 与旧 `from_hf` 逐字段一致 |
| `opentpu/llm/caps.py`      | `CAPS` 能力表；`Ready/Missing/Unsupported`；`check(spec, cfg) -> Report` | ~200 | 11 处拒绝点全部可由 `Report` 报出 |
| `opentpu/llm/templates.py` | `ArchSpec.template` → 运行时模块                                         | ~80  | 4 个模板各命中一次 |
| `tools/check_model.py`     | CLI `otpu-check-model`                                                 | ~200 | 对 5 家族与 1 个合成不支持模型给正确结论 |
| `docs/arch.md`             | 特征矩阵 + 8 步接入 checklist                                             | ~150 | — |

---

## 4. 修改文件（8 个）

| 路径:行 | 改动 | 估计行数 |
|---|---|---|
| `opentpu/llm/qwen3.py:96`           | 只把 `from_hf` 改为 `discover_hf(dir).to_spec()`；`Spec` 字段与 `check(cfg)` 仍留在 runtime 模块 | −16 / +7 |
| `opentpu/llm/lfm2.py:115`           | `from_hf` 改为委托；`:132` 的 raise 迁入 `caps.py` | −60 / +5 |
| `opentpu/llm/qwen35.py:152`         | 同上 | −70 / +5 |
| `opentpu/llm/gemma4.py:171`         | 同上；`:181/:188/:204` 三处 raise 迁入 `caps.py` | −90 / +5 |
| `opentpu/llm/llama.py:34`           | 改为委托；`:42/:75` raise 迁入 `caps.py` | −15 / +5 |
| `opentpu/llm/__init__.py:load_spec` | `if/elif` 链改为 `discover_hf → check → TEMPLATES.match` | −12 / +8 |
| `opentpu/llm/qwen3.py`（阶段 3）     | **保持原名**；docstring 明确共享执行原语职责；不拆 `dense.py`、不建兼容壳 | 文档级 |
| `moe.py` / `mtp.py` / `tiled.py` / `prefill.py` / `lfm2.py` / `qwen35.py` / `gemma4.py` | **保持** `from .qwen3 import …` 不变（避免大面积 import 迁移） | 0 |

---

## 5. 数据模型：`ArchSpec`

**设计决策**：通用核 + 特征位 + `extra`，**不做**全字段并集。

理由：gemma4 有 20+ 专属字段（`ple_dim` `global_theta` `k_eq_v`…）、
qwen35 有 10+（`lin_heads` `lin_dk` `pair_loop`…）。
若合并成扁平结构，会有 40+ 字段且多数为 `None`，比现在更难维护。

```python
@dataclass(frozen=True)
class ArchSpec:
    # ---- 通用核（所有模板都有）
    hidden: int
    layers: int
    n_q: int
    n_kv: int
    head_dim: int
    ffn: int
    vocab: int
    eps: float = 1e-6
    theta: float = 1e4
    tied: bool = True
    bos: int = 0
    eos: tuple = ()

    # ---- 特征位（决定"在不在支持集内"）
    template: str = "dense"      # dense | conv | hybrid_linear | moe | vision
    act: str = "silu"            # silu | gelu_tanh | gelu
    qk_norm: bool = False
    attn_bias: bool = False
    window: int = 0              # 0 = 无滑动窗口
    rope_scaling: str = ""       # "" | "longrope"
    rotary: int = 0              # partial RoPE 维度（0 = 全量）
    nope: tuple = ()             # 无 RoPE 的层号
    softcap: float = 0.0
    moe: bool = False

    # ---- 家族专属，不污染通用核
    extra: dict = field(default_factory=dict)

    # ---- 来源（报错与缓存键用）
    origin: str = ""
```

**关键接口**：

```python
def discover_hf(model_dir) -> ArchSpec:
    """只读 config.json；不加载权重、不建模型、不跑前向。"""
```

探测来源两类，优先级从高到低：
1. **config 字段**（快、稳定）：`hidden_size` / `num_hidden_layers` / `rope_theta` / `hidden_act` / `sliding_window` …
2. **模块树反射**（补 config 缺失）：`named_modules()` 里找 `self_attn.q_norm` → `qk_norm=True`；`q_proj.bias is not None` → `attn_bias=True`

> **阶段 1 只实现第 1 类**：纯 `config.json` 解析，不 import `torch`，测试可在只含 `config.json` 的 fixture 上离线跑。
> 第 2 类（meta device 反射）尚未实现，`--no-meta` 因此暂时没有对应代码；若确有字段只能从模块获得，再单独加。

---

## 6. 能力表：`caps.py`

```python
@dataclass(frozen=True)
class Ready:       note: str = ""
@dataclass(frozen=True)
class Missing:     file: str; work: str; est: str      # 能补，但还没补
@dataclass(frozen=True)
class Unsupported: reason: str                         # 不打算支持

CAPS = {
    "act":          Ready(),
    "qk_norm":      Ready(),
    "softcap":      Ready(),
    "attn_bias":    Missing("kernels/lib.py", "rope/rmsnorm 折叠 bias", "~10 行"),
    "window":       Missing("qwen3.py", "mask 生成加窗口", "~30 行"),
    "per_layer":    Missing("qwen3.py", "per-layer 覆盖", "~40 行"),
    "rope_scaling": Unsupported("rope_parameters() 只接受 default/longrope"),
    ...
}

@dataclass
class Report:
    ready: list
    missing: list
    unsupported: list
    hw_bad: list            # Spec.check(cfg) 的硬件映射失败项
    tensors_missing: list   # index.json 里没映射上的张量
    @property
    def ok(self) -> bool: ...
```

**`Report` 合并现有两处检查**：`Spec.check(cfg)`（`qwen3.py:128`，硬件映射）与新的能力检查，统一出口。

---

## 7. 模板匹配：`templates.py`

```python
TEMPLATES = {
    "dense":         ".qwen3",      # qwen3 / llama-like（阶段 3 调整：保持 qwen3.py 原名）
    "conv":          ".lfm2",       # LFM2（短卷积 + attention 混合）
    "hybrid_linear": ".qwen35",     # DeltaNet + attention
    "vision":        ".minicpmv",   # 视觉侧（语言模型仍是 qwen35 的 Spec）
}
def match(a: ArchSpec) -> types.ModuleType: ...
def build(a: ArchSpec, path) -> Spec: ...
```

**阶段 4 的现状**：`arch.py` 的 `TEMPLATE`（family → dense / conv / hybrid_linear）决定
`ArchSpec.template`；`templates.py` 只负责 `template → runtime module`。`load_spec` 改为
`discover_hf → caps.require → templates.build`，不再按 `model_type` 维护 if/elif 链。
MiniCPM-V 的顶层 `model_type=minicpmv4_7` 由 `arch.discover_hf` 从其 `text_config` 识别语言模型
（family=qwen35），`template` 标为 `vision`，由 `templates.build` 调用 `minicpmv.Spec.from_hf`。
按**模块树**判模板仍未实现；接入新架构仍需在 `arch.py` 的 `family_of` / `_KW` 与
`templates.py` 注册（阶段 5 的 checklist 会列出）。

---

## 8. 工具：`otpu-check-model`

```bash
otpu-check-model ~/models/Qwen4-7B            # 只读元数据
otpu-check-model ~/models/Qwen4-7B --target ypcb-00338
otpu-check-model ~/models/Qwen4-7B --dump-arch --json
```

| 参数 | 作用 |
|---|---|
| `--target <name>`          | 顺带跑硬件映射检查（`D` / `MCOLS` / `ACT_BLOCKS`） |
| `--wformat int8\|mix\|fp4` | 检查量化组合可用性 |
| `--dump-arch`              | 输出 `ArchSpec` JSON（可直接当 golden） |
| `--json`                   | 机器可读，接 CI |
| `--no-meta`                | 跳过模块树反射，仅用 config（transformers 不认新架构时的降级路径） |

输出示例：

```
ArchSpec   layers=32 hidden=4096 n_q=32 n_kv=8 head_dim=128 ffn=14336 vocab=151936
           template=dense  act=silu  qk_norm=True  attn_bias=True  window=0
模板       dense                  ✅
能力       19/20 Ready
           ✗ attn_bias  Missing  kernels/lib.py  ~10 行
硬件       Spec.check(cfg) 通过 (D=128, MCOLS=4)   ✅
权重       index.json 412 个张量全部映射           ✅
结论       补 1 项后可运行（预估 30 分钟）
```

---

## 9. 执行顺序（5 阶段，每阶段独立提交 + 可回滚）

### 阶段 0：冻结基线（0.5 天）

```bash
pytest -q tests/test_qwen3.py tests/test_lfm2.py tests/test_qwen35.py \
          tests/test_gemma4.py tests/test_gemma4_moe.py tests/test_lfm2_moe.py
python3 tools/validate.py --model qwen3
python3 tools/validate.py --model lfm2 --wformat fp4 --head-format int8
```

产出：`memo/l15_baseline.md`（记录输出/耗时） ｜ **回滚点**：`git tag l1_5-baseline`（已打）

### 阶段 1：`arch.py` + golden（2 天）—— 已完成

- 新建 `opentpu/llm/arch.py`：`ArchSpec` + 5 个家族适配器 `_kw_*` + `discover_hf(dir)` + `to_spec()`
- 新建 `tests/test_arch.py`：27 条（等价性 ×2、特征位 ×5、核心字段、模板、6 条拒绝路径）
- 新建离线固件 `tests/fixtures/arch/{qwen3,lfm2,qwen35,gemma4,llama}/config.json` 与 `golden.json`
- 5 处 `from_hf`（qwen3 / lfm2 / qwen35 / gemma4 / llama）改为 `discover_hf(...).to_spec()`

```bash
pytest -q tests/test_arch.py                          # 27 passed（约 0.5 s，无 torch 依赖）
pytest -q tests/test_qwen3.py tests/test_lfm2.py      # 数值必须不变
```

**回滚点**：`git tag l1_5-p1`（行为零变化）

#### `arch.py` 的作用

`arch.py` 是 `config.json` 的唯一读者：从里面取出维度（hidden / layers / heads / head_dim / ffn / vocab）、归一化与 RoPE 参数、
逐层类型（conv / full / linear）、停止符与 tied embedding，以及 MoE、KV 共享、per-layer 覆盖这类结构字段，装进 `ArchSpec`。
它把原先散在 5 个家族文件里的同类解析收拢到一处，家族文件只留下"怎么跑"（`Spec` 的字段与 `check`、`Image`、`Engine`、kernels），
所以结构不变的 checkpoint 只需改这一层。

`ArchSpec` 是**数据**，不是检查器：`extra["spec"]` 保存该家族 `Spec` 的构造参数，`to_spec()` 只做 `Spec(**kw)`、不再读文件，
因此特征位判错也不会改变构建结果——"行为逐字段不变"由 `golden.json` 比对证明。真正的"能不能跑"由阶段 2 的 `caps.check` 回答。

| | 输入 | 回答的问题 |
|---|---|---|
| `discover_hf` | 只有 `config.json` | 这个模型**是什么**（window=512、softcap=30、template=dense） |
| `caps.check` | `ArchSpec` + 硬件 `cfg` | 这个**机器**能不能跑、缺什么（同一模型在 m4 / m8 上结论不同） |

### 阶段 2：`caps.py` + `check_model.py`（2 天）

- 新建 `caps.py`，把 1.3 表中 11 处 raise 迁入
  （阶段 1 已把这些 raise 从各家族搬进 `arch.py` 的 `_kw_*`，阶段 2 再从那里迁出为能力表条目）
- 新建 `tests/test_caps.py`：每个 `Missing`/`Unsupported` 都有一条**能触发它的合成 config**
- 新建 `tools/check_model.py`

```bash
pytest -q tests/test_caps.py
python3 tools/check_model.py models/Qwen3-0.6B      # 应报全 Ready
python3 tools/check_model.py models/LFM2.5-230M     # 应报 conv 模板
```

**回滚点**：`git tag l15-p2`

### 阶段 3：保留 `qwen3.py` 原名，明确共享原语边界（调整方案，0.5 天）

原计划把 `qwen3.py` 改名为 `dense.py` 并保留 `qwen3.py` 兼容壳；实际检索发现
`qwen3.py` 被 `opentpu/host`、`serve`、`tools`、`tests` 等大量直接引用，改名只会增加
兼容层与 import 风险，不带来可维护性收益。**调整后的阶段 3：**

- **不改名、不拆文件**：不新增 `dense.py`，`qwen3.py` 保持原名与原实现；
- `qwen3.py` 同时承担轴 2 的共享执行原语（`_attention` / `_lm_head` / `Image` /
  `RunRows` / `Engine`）与 Qwen3 的 `Spec`/实现；在模块 docstring 中明确这一职责边界；
- 各家族模块继续使用 `from .qwen3 import ...`，不迁移私有 import（避免大面积改动）；
- `caps.py` 的 `Missing` 文件目标从原计划的 `dense.py` 改为 `qwen3.py`；
- 设计文档同步移除 `git mv` / 兼容壳 / `from .dense import` 相关要求。

```bash
pytest -q tests/test_arch.py tests/test_caps.py
# 定向导入/行为冒烟，不跑长时间全量测试
python3 -c "from opentpu.llm import qwen3, load_spec; print(qwen3.Spec)"
```

**回滚点**：`git tag l15-p3`

### 阶段 4：`templates.py` + `load_spec` 改造（1 天）

目的是把“架构发现”和“运行时模块选择”彻底分开：
arch.py 决定 ArchSpec.template，templates.py 决定该模板对应哪个运行时模块。

- 新建 `templates.py`：`TEMPLATES`（`dense→.qwen3`、`conv→.lfm2`、`hybrid_linear→.qwen35`、
  `vision→.minicpmv`）、`match(a)`、`build(a, path)`
- `__init__.py:load_spec` 的 `if/elif` 链 → `discover_hf → caps.require → templates.build`
- `arch.discover_hf` 识别 MiniCPM-V 的顶层 `model_type=minicpmv4_7`：从其 `text_config` 取
  language model 家族（qwen35），模板标为 `vision`，由 `templates.build` 调用
  `minicpmv.Spec.from_hf`（保持多模态路径不断）
- 定向验证，不跑长时间全量 pytest：

```bash
pytest -q tests/test_arch.py tests/test_caps.py tests/test_templates.py
python3 tools/check_model.py models/Qwen3-0.6B --json
```

**回滚点**：`git tag l15-p4`

### 阶段 5：文档（1 天）

- `docs/arch.md`：特征矩阵表 + 8 步接入 checklist
- 更新 `memo/MEMO.md` 的结论段

**合计：7～8 个工作日**

---

## 10. 测试清单

| 测试 | 状态 | 内容 |
|---|---|---|
| `tests/test_arch.py`          | 新增 | `to_spec()` 与旧 `from_hf` 逐字段一致 |
| `tests/test_caps.py`          | 新增 | 每个缺失特征有可触发它的合成 config |
| `tests/test_arch_variants.py` | 新增 | 翻转单个特征位（如加 `attn_bias`），探测器必须识别 |
| `tests/test_qwen3.py` 等 6 个  | **复用** | 数值回归；阶段 1/3/4 每步必跑 |
| `tools/validate.py`           | **复用** | ISA vs CPU golden，`--wformat` 组合 |
| `tools/compare_hf.py`         | **复用** | 与 Hugging Face 对拍 |

---

## 11. 纪律与风险

| 纪律 | 理由 |
|---|---|
| 只移动"描述"与"原语"，不动"数值" | 19 K 行已验证 bit-exact，是最贵的资产 |
| 每搬一个函数，跑一次对应家族测试 | 有现成测试，别浪费 |
| 追求"新增模型不碰 `qwen3.py` 的共享原语"，不追求"完美分层" | 过度抽象会让设备程序路径难追 |
| 每阶段一个 commit + tag | 独立可回滚 |
| 不顺手改数值实现 | 任何数值变化单独成 PR |

| 风险 | 对策 |
|---|---|
| `transformers` 版本漂移改模块名 | 每个特征位写多条命名模式；config 优先 |
| `trust_remote_code`（新架构 transformers 不认） | 隔离进程 import；失败降级 `--no-meta`（仅 config） |
| 探测器漏一个特征位 → 静默算错 | golden 测试 + `compare_hf.py` 数值对拍兜底 |
| 大量外部引用 `qwen3` | 保持 `qwen3.py` 原名，不引入兼容壳；import 零迁移风险 |
| 阶段 2 的 raise 迁移改错语义 | 测试先行：先写 `test_caps.py`，再删旧 raise |

---

## 12. 里程碑

| 阶段 | 工时 | 产出 | 判据 |
|---|---|---|---|
| 0 | 0.5 d | 基线快照 + tag | validate 输出可复现 |
| 1 |   2 d | `arch.py` + `test_arch.py` | `to_spec()` 与旧 `from_hf` 逐字段一致 |
| 2 |   2 d | `caps.py` + `check_model.py` | 11 处拒绝可报出 |
| 3 | 0.5 d | `qwen3.py` 保留原名 + 共享原语边界 | 定向测试绿、import 不断裂 |
| 4 |   1 d | `templates.py` + `load_spec` | `load_spec` if/elif 链被删除；4 个模板各命中一次 |
| 5 |   1 d | `docs/arch.md` | checklist 可照做 |

**总验收（L1.5 完成）**：
1. `otpu-check-model` 对 5 个现有家族全部报 `ok`
2. `pytest -q tests/` 与阶段 0 基线**逐项一致**
3. 模拟「新增 Qwen4」：复制 Qwen3 config 改名为 qwen4 → `otpu-check-model` 报"0 行改动可运行"
4. `qwen3.py` 保持原名；外部/内部 `from .qwen3 import` 均不断裂，且不新增 `dense.py`

---

## 13. 后续（L2 的接线预留）

L1.5 完成后若决定做 L2，以下三项可直接复用：

| L1.5 产物 | L2 用途 |
|---|---|
| `ArchSpec` | 编译缓存键 + 模板选择 |
| `caps.Report` | fallback manifest（哪个 op 落回 CPU） |
| `tests/test_arch.py` | L2 与 L1.5 的 A/B 回归网 |

**决策依据由 `otpu-check-model` 持续产出**：若新接入模型 85% 落在"0～30 行"，L2 的 6～8 K 行投入就不划算。