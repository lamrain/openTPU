"""L1.5 phase 2 (memo/L1_5_DESIGN.md 9): capability table and check_model.

Each capability in CAPS that can refuse a model has a synthetic config that triggers it:
the report names it, and Spec.from_hf/load_spec still refuses it (the old raise moved from
arch.py into caps.py).
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from opentpu.llm import arch, caps, load_spec
from opentpu.llm.check_model import format_text, inspect

ROOT = Path(__file__).resolve().parents[1]
FIX = Path(__file__).resolve().parent / "fixtures" / "arch"


def _config(name: str) -> dict:
    return json.loads((FIX / name / "config.json").read_text())


def _write(tmp_path: Path, c: dict) -> Path:
    tmp_path.mkdir(parents=True, exist_ok=True)
    (tmp_path / "config.json").write_text(json.dumps(c))
    return tmp_path


def _variant(tmp_path: Path, name: str, **changes) -> Path:
    c = _config(name)
    c.update(changes)
    return _write(tmp_path, c)


def _report(path: Path):
    return caps.check(arch.discover_hf(path))


# ---------------------------------------------------------------- supported fixtures
@pytest.mark.parametrize("name", ["qwen3", "llama", "lfm2", "qwen35", "gemma4"])
def test_supported_fixtures_are_ready(name):
    r = _report(FIX / name)
    assert r.ok, (r.missing, r.unsupported, r.notes)
    assert "template" in r.ready and "act" in r.ready
    assert caps.detail("template") and caps.detail("act")


def test_caps_table_has_the_designed_statuses():
    assert isinstance(caps.CAPS["attn_bias"], caps.Missing)
    assert isinstance(caps.CAPS["window"], caps.Missing)
    assert isinstance(caps.CAPS["per_layer"], caps.Missing)
    assert isinstance(caps.CAPS["rope_scaling"], caps.Unsupported)
    assert isinstance(caps.CAPS["moe_norm"], caps.Unsupported)
    assert isinstance(caps.CAPS["n_kv_global"], caps.Missing)
    assert isinstance(caps.CAPS["moe_bias"], caps.Missing)


# ---------------------------------------------------------------- Missing entries
def test_attn_bias_is_missing(tmp_path):
    p = _variant(tmp_path, "qwen3", attention_bias=True)
    a = arch.discover_hf(p)
    assert a.attn_bias
    r = caps.check(a)
    assert not r.ok and "attn_bias" in r.missing
    with pytest.raises(ValueError, match="biases"):
        load_spec(p)


def test_sliding_window_is_missing(tmp_path):
    p = _variant(tmp_path, "qwen3", use_sliding_window=True, sliding_window=4096)
    a = arch.discover_hf(p)
    assert a.window == 4096
    r = caps.check(a)
    assert not r.ok and "window" in r.missing
    with pytest.raises(ValueError, match="sliding"):
        load_spec(p)


def test_llama_mlp_bias_is_missing(tmp_path):
    p = _variant(tmp_path, "llama", mlp_bias=True)
    r = caps.check(arch.discover_hf(p))
    assert not r.ok and "attn_bias" in r.missing
    with pytest.raises(ValueError, match="biases"):
        load_spec(p)


def test_gemma4_per_layer_override_is_missing(tmp_path):
    # layer 0 of the fixture is a sliding layer: a per-layer head_dim there is not supported
    p = _variant(tmp_path, "gemma4", per_layer_config={"0": {"head_dim": 512}})
    a = arch.discover_hf(p)
    assert a.per_layer
    r = caps.check(a)
    assert not r.ok and "per_layer" in r.missing
    with pytest.raises(ValueError, match="per-layer"):
        load_spec(p)


def test_gemma4_global_kv_heads_is_missing(tmp_path):
    # a full layer with its own KV heads, without attention_k_eq_v: not supported
    p = _variant(tmp_path, "gemma4", per_layer_config={"1": {"num_key_value_heads": 2}})
    a = arch.discover_hf(p)
    r = caps.check(a)
    assert not r.ok and "n_kv_global" in r.missing
    with pytest.raises(ValueError, match="KV heads"):
        load_spec(p)


def test_lfm2_moe_without_bias_is_missing(tmp_path):
    c = _config("lfm2")
    c.update(model_type="lfm2_moe", num_experts=4, num_experts_per_tok=2,
             moe_intermediate_size=512, num_dense_layers=1, use_expert_bias=False)
    p = _write(tmp_path / "moe", c)
    a = arch.discover_hf(p)
    assert a.moe and a.moe_bias is False
    r = caps.check(a)
    assert not r.ok and "moe_bias" in r.missing
    with pytest.raises(ValueError, match="expert bias"):
        load_spec(p)


# ---------------------------------------------------------------- Unsupported entries
def test_rope_scaling_is_unsupported(tmp_path):
    p = _variant(tmp_path, "qwen3", rope_parameters={"rope_type": "yarn", "factor": 4.0,
                                                     "rope_theta": 1e6})
    a = arch.discover_hf(p)
    assert a.extra["rope_kind"] == "yarn"
    r = caps.check(a)
    assert not r.ok and "rope_scaling" in r.unsupported
    with pytest.raises(ValueError, match="RoPE type"):
        load_spec(p)


def test_qwen35_softmax_router_without_norm_is_unsupported(tmp_path):
    c = _config("qwen35")
    c.update(num_experts=4, num_experts_per_tok=2, moe_intermediate_size=512,
             shared_expert_intermediate_size=3072, norm_topk_prob=False)
    p = _write(tmp_path / "moe", c)
    a = arch.discover_hf(p)
    assert a.moe and a.moe_rule == "softmax" and a.moe_norm is False
    r = caps.check(a)
    assert not r.ok and "moe_norm" in r.unsupported
    with pytest.raises(ValueError, match="norm=False"):
        load_spec(p)


def test_gemma4_activation_is_unsupported(tmp_path):
    p = _variant(tmp_path, "gemma4", hidden_activation="silu")
    a = arch.discover_hf(p)
    r = caps.check(a)
    assert not r.ok and "act" in r.unsupported
    with pytest.raises(ValueError, match="not gelu_tanh"):
        load_spec(p)


def test_unknown_model_type_is_unsupported(tmp_path):
    p = _write(tmp_path / "unknown", {"model_type": "not_a_model"})
    a = arch.discover_hf(p)
    assert a.family == "unknown" and a.template == ""
    r = caps.check(a)
    assert not r.ok and "template" in r.unsupported
    with pytest.raises(ValueError, match="not supported"):
        load_spec(p)


def test_wformat_mix_without_a_mix_is_unsupported():
    a = arch.discover_hf(FIX / "lfm2")
    r = caps.check(a, wformat="mix")
    assert not r.ok and "wformat" in r.unsupported
    r = caps.check(a, wformat="int8")
    assert r.ok and "wformat" in r.ready


# ---------------------------------------------------------------- hardware mapping
def test_hw_bad_is_folded_into_report():
    from opentpu.isasim import board_config
    a = arch.discover_hf(FIX / "qwen3")
    r = caps.check(a, board_config(D=256))
    assert not r.ok and r.hw_bad
    assert "template" in r.ready


# ---------------------------------------------------------------- check_model
def test_check_model_inspect_and_text():
    res = inspect(str(FIX / "qwen3"), target="ypcb-00338")
    assert res["arch"]["family"] == "qwen3"
    assert res["report"]["ok"]
    txt = format_text(res)
    assert "ArchSpec" in txt and "dense" in txt and "通过" in txt
    assert res["tensors"] is None


def test_check_model_cli_json_jsonable(tmp_path, capsys):
    from opentpu.llm.check_model import main
    p = _variant(tmp_path, "qwen3", attention_bias=True)
    rc = main([str(p), "--json"])
    assert rc == 1
    out = json.loads(capsys.readouterr().out)
    assert out["arch"]["attn_bias"] is True
    assert "attn_bias" in out["report"]["missing"]
