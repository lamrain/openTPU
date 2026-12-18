"""The capability table and report (L1.5, memo/L1_5_DESIGN.md sections 6 and 9).

ArchSpec says what a checkpoint *is*; this module says whether the current code and a given
hardware configuration can run it:

    CAPS        feature -> Ready / Missing (could be added) / Unsupported (not planned)
    check(spec, cfg=None) -> Report: ready / missing / unsupported / hw_bad / tensors_missing
    require(spec)  raise ValueError when a model capability is missing or unsupported: the
                   family readers keep refusing what they refused before (from_hf's behaviour)

The per-family raise statements moved here from arch.py's readers: discovery can now describe
an unsupported config, while from_hf still refuses it and `tools/check_model.py` can explain
what is missing. Hardware mapping stays in each Spec.check(cfg) and is folded into hw_bad.
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Ready:
    note: str = ""


@dataclass(frozen=True)
class Missing:
    file: str
    work: str
    est: str


@dataclass(frozen=True)
class Unsupported:
    reason: str


# The capability table. A key is the feature; the status is the default verdict when the model
# uses that feature. Some keys (act, template) are Ready for supported values and reported as
# unsupported for a value outside the supported set; the report notes name the exact value.
CAPS = {
    "template": Ready("dense | conv | hybrid_linear | vision"),
    "act": Ready("silu; Gemma 4: gelu_tanh"),
    "qk_norm": Ready("RMSNorm on q and k heads"),
    "softcap": Ready("final logit softcapping"),
    "attn_bias": Missing("kernels/lib.py", "rope/rmsnorm 折叠 bias", "~10 行"),
    "window": Missing("qwen3.py", "mask 生成加窗口", "~30 行"),
    "per_layer": Missing("qwen3.py", "per-layer 覆盖", "~40 行"),
    "rope_scaling": Unsupported("rope_parameters() 只接受 default/longrope"),
    "moe_bias": Missing("moe.py", "expert bias 路由", "~20 行"),
    "moe_norm": Unsupported("a softmax router over all experts is not supported (norm=False)"),
    "n_kv_global": Missing("gemma4.py", "global layers' KV heads", "~30 行"),
    "wformat": Ready("int8 | int4 | fp4 | nvfp4 | mix"),
}


@dataclass
class Report:
    ready: list = field(default_factory=list)
    missing: list = field(default_factory=list)
    unsupported: list = field(default_factory=list)
    hw_bad: list = field(default_factory=list)
    tensors_missing: list = field(default_factory=list)
    notes: dict = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return not (self.missing or self.unsupported or self.hw_bad or self.tensors_missing)


def _ready(r: Report, key: str, note: str = "") -> None:
    r.ready.append(key)
    if note:
        r.notes[key] = note


def _missing(r: Report, key: str, note: str = "") -> None:
    r.missing.append(key)
    if note:
        r.notes[key] = note


def _unsupported(r: Report, key: str, note: str = "") -> None:
    r.unsupported.append(key)
    if note:
        r.notes[key] = note


def detail(key: str, report: Report | None = None) -> str:
    """A one-line explanation of a capability report item."""
    if report is not None and key in report.notes:
        return report.notes[key]
    c = CAPS.get(key)
    if isinstance(c, Missing):
        return f"Missing ({c.file}: {c.work}, {c.est})"
    if isinstance(c, Unsupported):
        return f"Unsupported ({c.reason})"
    if isinstance(c, Ready):
        return f"Ready ({c.note})" if c.note else "Ready"
    return ""


def check(spec, cfg=None, wformat: str | None = None,
          tensors_missing=()) -> Report:
    """Check the model's feature flags (and, when cfg is given, its hardware mapping)."""
    r = Report(tensors_missing=list(tensors_missing))
    extra = spec.extra or {}

    # ---- which model/runtime
    if spec.family == "unknown" or not spec.template:
        mt = extra.get("model_type")
        _unsupported(r, "template",
                     f"model type {mt!r} is not supported (no template for it)")
    else:
        _ready(r, "template")

    # ---- activation
    if spec.family == "gemma4" and not extra.get("act_ok", True):
        _unsupported(r, "act", f"activation {spec.act} is not gelu_tanh")
    else:
        _ready(r, "act")

    if spec.qk_norm:
        _ready(r, "qk_norm")
    if spec.softcap:
        _ready(r, "softcap")

    # ---- attention biases (Qwen3's attention_bias, Llama-likes' attention / MLP biases)
    if spec.attn_bias:
        _missing(r, "attn_bias",
                 "attention / MLP biases are not supported"
                 if spec.family == "llama" else "attention biases are not supported")

    # ---- sliding windows: Gemma 4 and Phi-3 have their own supported paths; Qwen3 and
    # SmolLM3's use_sliding_window do not
    if spec.window:
        mt = extra.get("model_type")
        if spec.family == "gemma4" or (spec.family == "llama" and mt == "phi3"):
            _ready(r, "window")
        else:
            _missing(r, "window", "sliding-window attention is not supported")

    # ---- per-layer config overrides (Gemma 4's unsupported shapes)
    if spec.per_layer:
        _missing(r, "per_layer", "per-layer config override is not supported")

    # ---- RoPE scaling
    rope_kind = extra.get("rope_kind", "default")
    if spec.family == "gemma4":
        if not extra.get("rope_ok", True):
            _unsupported(r, "rope_scaling",
                         "RoPE types other than default (sliding) / proportional (global)")
        else:
            _ready(r, "rope_scaling")
    elif spec.family == "llama":
        if rope_kind not in ("default", "longrope"):
            _unsupported(r, "rope_scaling", f"RoPE type {rope_kind!r} is not supported")
        elif rope_kind == "longrope":
            _ready(r, "rope_scaling")
        else:
            _ready(r, "rope_scaling")
    else:
        if rope_kind != "default":
            _unsupported(r, "rope_scaling", f"RoPE type {rope_kind!r} is not supported")
        else:
            _ready(r, "rope_scaling")

    # ---- MoE router capabilities
    if spec.moe:
        if spec.moe_rule == "softmax" and not spec.moe_norm:
            _unsupported(r, "moe_norm")
        else:
            _ready(r, "moe_norm")
        if not spec.moe_bias:
            _missing(r, "moe_bias", "LFM2-MoE without the expert bias is not supported")

    # ---- Gemma 4 global layers' KV heads
    if spec.family == "gemma4" and extra.get("kv_bad"):
        _missing(r, "n_kv_global",
                 f"global layers' KV heads {extra.get('kv_global')} are not supported")

    # ---- the requested weight format (optional)
    if wformat:
        from . import formats as FM
        if wformat == FM.MIX:
            mix = extra.get("spec", {}).get("mix", "")
            if mix:
                _ready(r, "wformat", f"mix: {mix}")
            else:
                _unsupported(r, "wformat", "this model has no recommended mix (Spec.mix)")
        elif wformat in FM.FORMATS:
            _ready(r, "wformat", wformat)
        else:
            _unsupported(r, "wformat",
                         f"weight format {wformat!r}: one of {', '.join(FM.FORMATS)} or mix")

    # ---- hardware mapping (Spec.check(cfg))
    if cfg is not None and extra.get("spec_class"):
        try:
            spec.to_spec().check(cfg)
        except ValueError as e:
            msg = str(e)
            prefix = "model does not map onto this openTPU config: "
            if msg.startswith(prefix):
                r.hw_bad += msg[len(prefix):].split("; ")
            else:
                r.hw_bad.append(msg)
    return r


def require(spec) -> None:
    """Refuse a model whose capabilities are missing or unsupported (from_hf's old raises).

    Hardware mapping is checked later by Spec.check(cfg), as before: from_hf has no cfg.
    """
    r = check(spec)
    if r.missing or r.unsupported:
        parts = []
        for k in r.missing:
            parts.append(r.notes.get(k) or f"{k}: {detail(k, r)}")
        for k in r.unsupported:
            parts.append(r.notes.get(k) or f"{k}: {detail(k, r)}")
        raise ValueError("; ".join(parts))
