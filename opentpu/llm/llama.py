"""Llama-like decoders on openTPU: SmolLM3 (e.g. SmolLM3-3B) and Phi-3 / Phi-4-mini.

They are Qwen3 (qwen3.py) without the RMSNorm on each q and k head, so they run on Qwen3's
Spec, DRAM image, kernels and Engine; this module only reads their configs (spec_from_hf).
What differs from Qwen3, all in qwen3.py and off for Qwen3:
  qk_norm   False: no q_norm / k_norm
  nope      SmolLM3's layers without RoPE (config no_rope_layers[i] == 0, every 4th layer):
            one hardware loop still runs every layer, each with a rope gate (qwen3._rope_gate)
  rotary    partial RoPE (Phi-3 partial_rotary_factor 0.75: 96 of 128 dimensions; the others
            pass through, as Qwen3.5's)
  rope_div, rope_scale
            LongRoPE (Phi-3 rope_scaling type longrope): the short factors divide the
            frequencies, the attention factor scales cos and sin; the KV capacity stays within
            original_max_position_embeddings (ctx), where Hugging Face uses the short factors
  embed     "int8": the embedding rows are int8 per 128 (their vocabularies, 128K and 200K,
            make an fp32 table 1-2.4 GB): the device gathers them from the tied int8 LM head
            (kernels.gather.gather_row)
Phi-3's fused qkv_proj and gate_up_proj are read as separate q/k/v and gate/up projections
(qwen3.Weights).
"""
from __future__ import annotations

from .qwen3 import Spec

MODEL_TYPES = ("llama", "smollm3", "phi3")


def spec_from_hf(model_dir) -> Spec:
    """The qwen3.Spec of a SmolLM3 / Phi-3 / Llama checkpoint (arch.discover_hf reads its
    config.json; L1.5)."""
    from .arch import discover_hf
    from . import caps
    a = discover_hf(model_dir)
    if a.family != "llama":
        raise ValueError(f"{model_dir}: not a Llama-like checkpoint ({a.family})")
    caps.require(a)
    return a.to_spec()
