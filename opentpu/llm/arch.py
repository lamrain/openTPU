"""The architecture description layer (L1.5, memo/L1_5_DESIGN.md section 5): one place that
reads a checkpoint's config.json and says what the model *is*, so that a new checkpoint of a
known shape needs no new code.

    ArchSpec   the description: a common core, the feature flags the kernels branch on, and
               `extra` for a family's own fields (Gemma 4's PLE width, Qwen3.5's DeltaNet
               heads). `extra["spec"]` holds the exact kwargs of the family's Spec, so
               `to_spec()` rebuilds what the family's from_hf built before: this module is
               the only reader of config.json, the family modules keep the runtime.

    discover_hf(model_dir)   config.json -> ArchSpec. No weights, no torch, no forward: the
               config-only path is enough to describe a model (tests run it on fixtures).

The families: qwen3, the Llama-likes (llama / smollm3 / phi3, on qwen3's Spec), lfm2,
qwen35 and gemma4. MiniCPM-V has its own VisionSpec (minicpmv.py) and is not covered here.

The flags are for reporting (caps.py) and for choosing the runtime (templates.py); the exact
values stay in `extra["spec"]`, so a flag can never quietly change what gets built.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

from . import formats as FM


def _rope_raw(c: dict) -> tuple[dict, str]:
    """(the config's RoPE parameters, its type) without refusing an unsupported type: caps.py
    judges the type, so discovery can still describe the model."""
    rp = dict(c.get("rope_scaling") or {})
    rp.update(c.get("rope_parameters") or {})
    return rp, rp.get("rope_type", rp.get("type", "default"))

# the config's model_type -> family (as llm/__init__.py:load_spec dispatches; llama.py's
# MODEL_TYPES is read from it, so the two cannot drift)
QWEN35_TYPES = ("qwen3_5", "qwen3_5_text", "qwen3_5_moe", "qwen3_5_moe_text")
LFM2_TYPES = ("lfm2", "lfm2_moe")
GEMMA4_TYPES = ("gemma4", "gemma4_text")
MINICPMV_TYPES = ("minicpmv4_7",)

# the runtime each family's Spec is built from, and the template (templates.py) it runs on
SPEC_CLASS = {"qwen3": "qwen3", "llama": "qwen3", "lfm2": "lfm2", "qwen35": "qwen35",
              "gemma4": "gemma4"}
TEMPLATE = {"qwen3": "dense", "llama": "dense", "gemma4": "dense", "lfm2": "conv",
            "qwen35": "hybrid_linear"}


@dataclass(frozen=True)
class ArchSpec:
    """What a checkpoint is (memo/L1_5_DESIGN.md section 5)."""
    # ---- the common core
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

    # ---- the feature flags (caps.py judges these; templates.py picks the runtime)
    family: str = ""
    template: str = "dense"      # dense | conv | hybrid_linear | vision
    act: str = "silu"            # silu | gelu_tanh
    qk_norm: bool = False
    attn_bias: bool = False
    window: int = 0              # 0: no sliding window
    rope_scaling: str = ""       # "" | "longrope" | "proportional"
    rotary: int = 0              # partial RoPE dimensions (0: all of head_dim)
    nope: tuple = ()             # layers without RoPE
    softcap: float = 0.0
    moe: bool = False
    # capability details (caps.py): a flag here names what the config uses, whether supported
    # or not, so the report can say what is missing without discovery failing
    per_layer: bool = False
    moe_bias: bool = True
    moe_norm: bool = True
    moe_rule: str = ""
    n_kv_global: int = 0

    # ---- the family's own fields, and the exact Spec kwargs
    extra: dict = field(default_factory=dict)
    origin: str = ""

    def to_spec(self):
        """The family's Spec, exactly as that family's from_hf built it (before L1.5)."""
        cls = self.extra.get("spec_class")
        kw = dict(self.extra["spec"])
        if cls == "qwen3":
            from .qwen3 import Spec
        elif cls == "lfm2":
            from .lfm2 import Spec
        elif cls == "qwen35":
            from .qwen35 import Spec
        elif cls == "gemma4":
            from .gemma4 import Spec
        else:
            raise ValueError(f"{self.origin}: unknown spec class {cls!r}")
        return Spec(**kw)


def _config(model_dir) -> dict:
    return json.loads((Path(model_dir) / "config.json").read_text())


def _eos(model_dir, c: dict, default):
    """The stop ids: the config's, the generation config's over it, one tuple."""
    eos = c.get("eos_token_id", default)
    g = Path(model_dir) / "generation_config.json"
    if g.exists():
        eos = json.loads(g.read_text()).get("eos_token_id", eos)
    return tuple(eos) if isinstance(eos, list) else (eos,)


# ---------------------------------------------------------------- per-family Spec kwargs
# Each returns the kwargs its family's Spec takes, moved verbatim from that family's from_hf:
# the arithmetic (LFM2's ff adjustment, Gemma 4's KV sharing, LongRoPE's factors) is unchanged.
def _kw_qwen3(model_dir):
    c = _config(model_dir)
    rp, _ = _rope_raw(c)
    return c, dict(
        hidden=c["hidden_size"], layers=c["num_hidden_layers"],
        n_q=c["num_attention_heads"], n_kv=c["num_key_value_heads"],
        head_dim=c.get("head_dim") or c["hidden_size"] // c["num_attention_heads"],
        ffn=c["intermediate_size"], vocab=c["vocab_size"], eps=c["rms_norm_eps"],
        theta=rp.get("rope_theta") or c.get("rope_theta") or 10000.0,
        tied=c.get("tie_word_embeddings", True),
        bos=c.get("bos_token_id", 151643), eos=_eos(model_dir, c, 151645),
        mix=FM.mix_for(c))


def _kw_llama(model_dir):
    from .llama import MODEL_TYPES
    c = _config(model_dir)
    mt = c.get("model_type")
    if mt not in MODEL_TYPES:
        raise ValueError(f"{model_dir}: model type {mt!r} is not a Llama-like one {MODEL_TYPES}")
    H, nq = c["hidden_size"], c["num_attention_heads"]
    d = c.get("head_dim") or H // nq
    L = c["num_hidden_layers"]
    rp, kind = _rope_raw(c)
    theta = rp.get("rope_theta", c.get("rope_theta", 10000.0))
    rotary = int(d * rp.get("partial_rotary_factor", c.get("partial_rotary_factor", 1.0)))
    extra: dict = {}
    if kind == "longrope":
        orig = rp.get("original_max_position_embeddings",
                      c.get("original_max_position_embeddings"))
        factor = rp.get("factor") or c["max_position_embeddings"] / orig
        af = rp.get("attention_factor")
        if af is None:
            af = 1.0 if factor <= 1.0 else math.sqrt(1 + math.log(factor) / math.log(orig))
        extra = dict(rope_div=tuple(float(f) for f in rp["short_factor"]), rope_scale=af,
                     ctx=orig)
        if len(extra["rope_div"]) != rotary // 2:
            raise ValueError(f"{len(extra['rope_div'])} short factors for {rotary // 2} "
                             f"frequencies")
    # Phi-3's sliding window (Hugging Face masks the keys at or before q - window; this code
    # has none): the KV capacity stays within it, where no key is masked
    window = c.get("sliding_window")
    if mt == "phi3" and window:
        extra["ctx"] = min(extra.get("ctx") or window, window)
    if mt == "smollm3":
        flags = c.get("no_rope_layers")
        if flags is None:                               # SmolLM3Config's default
            n = c.get("no_rope_layer_interval", 4)
            flags = [int((i + 1) % n != 0) for i in range(L)]
        extra["nope"] = tuple(i for i, f in enumerate(flags) if not f)
    return c, dict(
        hidden=H, layers=L, n_q=nq, n_kv=c["num_key_value_heads"], head_dim=d,
        ffn=c["intermediate_size"], vocab=c["vocab_size"], eps=c["rms_norm_eps"],
        theta=theta, tied=c.get("tie_word_embeddings", False),
        bos=c.get("bos_token_id"), eos=_eos(model_dir, c, None),
        qk_norm=False, rotary=0 if rotary == d else rotary, embed="int8",
        mix=FM.mix_for(c), **extra)


def _kw_lfm2(model_dir):
    from .lfm2 import CONV, ATTN
    c = _config(model_dir)
    ff = c["intermediate_size"]
    if c.get("block_auto_adjust_ff_dim"):        # as Lfm2MLP sizes it
        ff = int(2 * ff / 3)
        if c.get("block_ffn_dim_multiplier") is not None:
            ff = int(c["block_ffn_dim_multiplier"] * ff)
            m = c["block_multiple_of"]
            ff = m * ((ff + m - 1) // m)
    rope, _ = _rope_raw(c)
    moe = None
    if c.get("model_type") == "lfm2_moe":
        from . import moe as MO
        moe = MO.MoESpec(E=c["num_experts"], k=c["num_experts_per_tok"],
                         ffn=c["moe_intermediate_size"], first=c["num_dense_layers"],
                         norm=c.get("norm_topk_prob", True),
                         scale=c.get("routed_scaling_factor", 1.0))
    return c, dict(
        hidden=c["hidden_size"],
        kinds=tuple(ATTN if t == "full_attention" else CONV for t in c["layer_types"]),
        n_q=c["num_attention_heads"], n_kv=c["num_key_value_heads"],
        head_dim=c.get("head_dim") or c["hidden_size"] // c["num_attention_heads"],
        ffn=ff, vocab=c["vocab_size"], conv_k=c.get("conv_L_cache", 3),
        eps=c.get("norm_eps", 1e-5),
        theta=rope.get("rope_theta", c.get("rope_theta", 1e6)),
        tied=c.get("tie_word_embeddings", c.get("tie_embedding", True)),
        bos=c.get("bos_token_id", 1), eos=_eos(model_dir, c, 7), moe=moe,
        # a MoE's DRAM beside its layers is expert slots: its table int8
        embed="int8" if moe is not None else "f32", mix=FM.mix_for(c))


def _kw_qwen35(model_dir):
    from .qwen35 import LIN, ATTN, EMBED_F32_MAX
    top = _config(model_dir)
    c = top.get("text_config", top)
    rope, _ = _rope_raw(c)                      # (mRoPE: 1-D RoPE for text)
    d = c.get("head_dim") or c["hidden_size"] // c["num_attention_heads"]
    eos = c.get("eos_token_id")                 # (a null one: the default's)
    eos = tuple(e for e in (eos if isinstance(eos, list) else [eos]) if e is not None) \
        or (248044,)
    moe = None
    if "num_experts" in c:                  # Qwen3.5-MoE: softmax top-k, a shared expert
        from . import moe as MO
        moe = MO.MoESpec(E=c["num_experts"], k=c["num_experts_per_tok"],
                         ffn=c["moe_intermediate_size"], rule="softmax",
                         norm=c.get("norm_topk_prob", True),
                         shared=c["shared_expert_intermediate_size"])
    return c, dict(
        hidden=c["hidden_size"],
        kinds=tuple(ATTN if t == "full_attention" else LIN for t in c["layer_types"]),
        n_q=c["num_attention_heads"], n_kv=c["num_key_value_heads"], head_dim=d,
        rope_dim=int(d * rope.get("partial_rotary_factor", 1.0)),
        lin_heads=c["linear_num_value_heads"], lin_dk=c["linear_key_head_dim"],
        lin_dv=c["linear_value_head_dim"],
        ffn=moe.shared if moe is not None else c["intermediate_size"],
        vocab=c["vocab_size"], conv_k=c.get("linear_conv_kernel_dim", 4),
        eps=c.get("rms_norm_eps", 1e-6), theta=rope.get("rope_theta", 1e7),
        tied=top.get("tie_word_embeddings", c.get("tie_word_embeddings", True)),
        eos=(248046,) + tuple(e for e in eos if e != 248046),   # <|im_end|> first
        lin_kheads=c["linear_num_key_heads"], moe=moe,
        # a MoE's DRAM beside its layers is expert slots: its table int8 at any size
        embed="int8" if moe is not None
        or 4 * c["vocab_size"] * c["hidden_size"] > EMBED_F32_MAX else "f32",
        mix=FM.mix_for(c))


def _kw_gemma4(model_dir):
    from .gemma4 import FULL, SLIDE
    top = _config(model_dir)
    c = top.get("text_config", top)
    L = c["num_hidden_layers"]
    kinds = tuple(FULL if t == "full_attention" else SLIDE for t in c["layer_types"])
    # the global layers' head size and KV heads: global_head_dim / num_global_key_value_heads
    # (the checkpoint's config), or per-layer overrides (transformers >= 5.17's); caps.py refuses
    # the shapes outside these, so discovery describes what it can
    raw_over = {int(i): v for i, v in (c.get("per_layer_config") or {}).items()}
    over = {i: v for i, v in raw_over.items()
            if 0 <= i < L and kinds[i] == FULL
            and not (set(v) - {"head_dim", "num_key_value_heads"})}
    # (HF: num_global_key_value_heads only with attention_k_eq_v)
    kev = bool(c.get("attention_k_eq_v"))
    gkv = {v.get("num_key_value_heads") for v in over.values()} | \
        {c.get("num_global_key_value_heads") if kev else None}
    gkv -= {None}
    gds = {v["head_dim"] for v in over.values() if "head_dim" in v}
    first = L - c.get("num_kv_shared_layers", 0)
    src = tuple(i if i < first else max(j for j in range(first) if kinds[j] == kinds[i])
                for i in range(L))
    wide = c.get("use_double_wide_mlp", False)
    ff = c["intermediate_size"]
    rp = c.get("rope_parameters") or {}
    g, s = rp.get("full_attention", {}), rp.get("sliding_attention", {})
    gd = c.get("global_head_dim") or (next(iter(gds)) if len(gds) == 1 else c["head_dim"])
    moe = c.get("enable_moe_block", False)
    # the stop ids: <eos>, <turn|> (a turn's end) and the generation config's, as Hugging
    # Face's generate stops (the instruct checkpoints': <|tool_response>, 50, too)
    eos, gc = [], Path(model_dir) / "generation_config.json"
    for e in (c.get("eos_token_id", 1), 106,
              json.loads(gc.read_text()).get("eos_token_id") if gc.exists() else None):
        eos += e if isinstance(e, list) else [] if e is None else [e]
    # int8 layers that do not fit: the head and the gate / up projections of the first half of
    # the layers with their own K / V in fp4 (gemma-4-E4B-it's: the MLPs of the second half
    # cost it the most; a third loop, 2-row prompt runs; docs/formats.md)
    fit = f"head=fp4,gateup@0-{first // 2 - 1}=fp4" if first > 1 else "head=fp4"
    if moe:                 # a MoE's DRAM beside its layers is expert slots (Image experts)
        fit = ""
    return c, dict(
        hidden=c["hidden_size"], kinds=kinds, kv_src=src,
        ffn=tuple(2 * ff if wide and i >= first > 0 else ff for i in range(L)),
        n_q=c["num_attention_heads"], n_kv=c["num_key_value_heads"],
        head_dim=c["head_dim"], global_head_dim=gd, vocab=c["vocab_size"],
        ple_dim=c["hidden_size_per_layer_input"], window=c["sliding_window"],
        theta=s.get("rope_theta", 1e4), global_theta=g.get("rope_theta", 1e6),
        global_rot=int(g.get("partial_rotary_factor", 1.0) * gd // 2),
        eps=c.get("rms_norm_eps", 1e-6),
        softcap=c.get("final_logit_softcapping"),
        tied=top.get("tie_word_embeddings", c.get("tie_word_embeddings", True)),
        bos=c.get("bos_token_id", 2), eos=tuple(dict.fromkeys(eos)), fit_formats=fit,
        mix=FM.mix_for(c), n_kv_global=min(gkv) if gkv else 0, k_eq_v=kev,
        experts=c["num_experts"] if moe else 0,
        top_k=c["top_k_experts"] if moe else 0,
        expert_ffn=c["moe_intermediate_size"] if moe else 0, k_rows=moe)


_KW = {"qwen3": _kw_qwen3, "llama": _kw_llama, "lfm2": _kw_lfm2, "qwen35": _kw_qwen35,
       "gemma4": _kw_gemma4}


def family_of(config: dict) -> str:
    """The family of a config's model_type (the language model of a vision checkpoint is
    its text_config's family)."""
    from .llama import MODEL_TYPES
    t = config.get("model_type")
    if t in MINICPMV_TYPES and isinstance(config.get("text_config"), dict):
        return family_of(config["text_config"])
    if t == "qwen3":
        return "qwen3"
    if t in LFM2_TYPES:
        return "lfm2"
    if t in QWEN35_TYPES:
        return "qwen35"
    if t in GEMMA4_TYPES:
        return "gemma4"
    if t in MODEL_TYPES:
        return "llama"
    return "unknown"


def _gemma_rules(c: dict, kw: dict) -> dict:
    """Gemma 4's capability details (the conditions its reader used to refuse), kept as data
    for caps.py: unsupported per-layer overrides, global KV heads, RoPE types, activation."""
    from .gemma4 import FULL
    kinds = kw.get("kinds") or ()
    L = len(kinds)
    raw_over = {int(i): v for i, v in (c.get("per_layer_config") or {}).items()}
    bad_per = any(not (0 <= i < L) or kinds[i] != FULL
                  or set(v) - {"head_dim", "num_key_value_heads"}
                  for i, v in raw_over.items())
    gds = {v["head_dim"] for v in raw_over.values() if "head_dim" in v}
    if len(gds) > 1:
        bad_per = True
    kev = bool(c.get("attention_k_eq_v"))
    gkv = {v.get("num_key_value_heads") for v in raw_over.values()} | \
        {c.get("num_global_key_value_heads") if kev else None}
    gkv -= {None}
    kv_bad = len(gkv) > 1 or (not kev and gkv - {kw.get("n_kv")})
    rp = c.get("rope_parameters") or {}
    g, s = rp.get("full_attention", {}), rp.get("sliding_attention", {})
    rope_ok = g.get("rope_type", "proportional") == "proportional" and \
        s.get("rope_type", "default") == "default"
    act_raw = c.get("hidden_activation", "gelu_pytorch_tanh")
    act_ok = act_raw in ("gelu_tanh", "gelu_pytorch_tanh")
    return {"per_layer_bad": bad_per, "kv_global": sorted(gkv), "kv_bad": kv_bad,
            "rope_ok": rope_ok, "rope_g": g.get("rope_type", "proportional"),
            "rope_s": s.get("rope_type", "default"), "act_raw": act_raw, "act_ok": act_ok}


def _describe(family: str, kw: dict, origin: str, c: dict,
              template: str | None = None) -> ArchSpec:
    """The common core and the flags over one family's kwargs (the exact values stay in
    extra["spec"]: a flag is for reporting and for choosing the runtime)."""
    ffn = kw["ffn"]
    if isinstance(ffn, tuple):
        ffn = next((f for f in ffn if f), 0)
    layers = kw.get("layers")
    if layers is None:
        layers = len(kw.get("kinds") or ())
    rotary = int(kw.get("rotary") or 0)
    if family == "gemma4":                   # the global layers' partial RoPE, in pairs
        rotary = int(kw.get("global_rot") or 0)
    mt = c.get("model_type")
    rp, rope_kind = _rope_raw(c)
    window = int(kw.get("window") or 0)
    if family == "qwen3":
        window = int(c.get("sliding_window") or 1) if c.get("use_sliding_window") else 0
    elif family == "llama":
        window = (int(c.get("sliding_window") or 1)
                  if (c.get("use_sliding_window")
                      or (mt == "phi3" and c.get("sliding_window"))) else 0)
    attn_bias = bool(c.get("attention_bias") or c.get("mlp_bias"))
    act = "gelu_tanh" if family == "gemma4" else "silu"
    meta = _gemma_rules(c, kw) if family == "gemma4" else {}
    if family == "gemma4":
        act = "gelu_tanh" if meta["act_ok"] else meta["act_raw"]
    moe_rule = ""
    moe_bias = bool(c.get("use_expert_bias", True))
    moe_norm = bool(c.get("norm_topk_prob", True))
    if family == "lfm2" and kw.get("moe") is not None:
        moe_rule = "sigmoid_bias"
    elif family == "qwen35" and kw.get("moe") is not None:
        moe_rule = "softmax"
    elif family == "gemma4" and kw.get("experts"):
        moe_rule = "softmax"
    if family == "gemma4":
        rope_scaling = "proportional" if meta["rope_ok"] else \
            f"{meta['rope_g']}/{meta['rope_s']}"
    else:
        rope_scaling = "" if rope_kind == "default" else rope_kind
    return ArchSpec(
        hidden=kw["hidden"], layers=layers, n_q=kw["n_q"], n_kv=kw["n_kv"],
        head_dim=kw["head_dim"], ffn=ffn, vocab=kw["vocab"],
        eps=float(kw.get("eps") or 0.0), theta=float(kw.get("theta") or 0.0),
        tied=bool(kw.get("tied", True)), bos=int(kw.get("bos") or 0),
        eos=tuple(kw.get("eos") or ()),
        family=family, template=template or TEMPLATE[family],
        act=act,
        # qwen3.Spec's own default is True (its from_hf passes no qk_norm); the Llama-likes
        # pass False and the other families have no q / k norm at all
        qk_norm=bool(kw.get("qk_norm", family == "qwen3")),
        attn_bias=attn_bias,
        window=window,
        rope_scaling=rope_scaling,
        rotary=rotary,
        nope=tuple(kw.get("nope") or ()),
        softcap=float(kw.get("softcap") or 0.0),
        moe=kw.get("moe") is not None or bool(kw.get("experts")),
        per_layer=bool(meta.get("per_layer_bad", False)),
        moe_bias=moe_bias, moe_norm=moe_norm, moe_rule=moe_rule,
        n_kv_global=int(meta.get("kv_global", [0])[0]) if meta.get("kv_global") else 0,
        extra={"spec_class": SPEC_CLASS[family], "spec": kw, "family": family,
               "model_type": mt, "rope_kind": rope_kind, "rope_ok": meta.get("rope_ok", True),
               "rope_g": meta.get("rope_g", ""), "rope_s": meta.get("rope_s", ""),
               "kv_global": meta.get("kv_global", []), "kv_bad": meta.get("kv_bad", False),
               "act_ok": meta.get("act_ok", True)},
        origin=str(origin))


def _describe_unknown(c: dict, origin: str) -> ArchSpec:
    """A config of a model_type no template handles: enough core fields to report it."""
    t = c.get("text_config", c)
    hidden = int(t.get("hidden_size") or 0)
    nq = int(t.get("num_attention_heads") or 0)
    return ArchSpec(
        hidden=hidden, layers=int(t.get("num_hidden_layers") or 0), n_q=nq,
        n_kv=int(t.get("num_key_value_heads") or nq), head_dim=int(t.get("head_dim") or
                                                                 (hidden // nq if nq else 0)),
        ffn=int(t.get("intermediate_size") or 0), vocab=int(t.get("vocab_size") or 0),
        family="unknown", template="",
        extra={"spec_class": None, "spec": {}, "family": "unknown",
               "model_type": c.get("model_type"), "rope_kind": "", "rope_ok": True,
               "kv_global": [], "kv_bad": False, "act_ok": True},
        origin=str(origin))


def discover_hf(model_dir) -> ArchSpec:
    """config.json -> ArchSpec (no weights, no torch, no forward)."""
    top = _config(model_dir)
    vision = top.get("model_type") in MINICPMV_TYPES
    c = top.get("text_config", top) if vision else top
    family = family_of(c)
    if family == "unknown":
        return _describe_unknown(top, model_dir)
    if family in ("qwen35", "gemma4"):
        c = top.get("text_config", c)
    _, kw = _KW[family](model_dir)
    return _describe(family, kw, model_dir, c,
                     template="vision" if vision else None)
