"""L1.5 phase 1 (memo/L1_5_DESIGN.md 9): `arch.discover_hf` must build exactly the Spec each
family's `from_hf` built before the architecture description moved into arch.py.

The goldens in fixtures/arch/golden.json were captured from the family readers themselves
(before the move), so these tests compare the new single reader against the old five; the
fixtures are config.json alone, so no checkpoint has to be downloaded (the repository's
checkpoints are added when they are there).

The rejection paths are checked too: discovery describes the config, caps.py reports the
capability (phase 2), and each family reader / load_spec still refuses it, and a family keeps
refusing another's config.
"""
from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import pytest

from opentpu.llm import arch, load_spec

ROOT = Path(__file__).resolve().parents[1]
FIX = Path(__file__).resolve().parent / "fixtures" / "arch"
GOLDEN = json.loads((FIX / "golden.json").read_text())

# the fixtures, and the checkpoints the repository has (their cases are skipped without them)
CASES = {n: FIX / n for n in arch.SPEC_CLASS}
for _name, _dir in (("Qwen3-0.6B", "models/Qwen3-0.6B"), ("LFM2.5-230M", "models/LFM2.5-230M")):
    if (ROOT / _dir / "config.json").exists():
        CASES[_name] = ROOT / _dir


def dump(o):
    """A Spec (and the MoESpec it holds) as plain JSON types, as golden.json was written."""
    if dataclasses.is_dataclass(o):
        return {f.name: dump(getattr(o, f.name)) for f in dataclasses.fields(o)}
    if isinstance(o, (tuple, list)):
        return [dump(v) for v in o]
    if isinstance(o, dict):
        return {str(k): dump(v) for k, v in o.items()}
    if isinstance(o, (str, int, float, bool)) or o is None:
        return o
    return repr(o)


def case(name):
    p = CASES.get(name)
    if p is None:
        pytest.skip(f"{name}: checkpoint not downloaded")
    return p


# ---------------------------------------------------------------- the Spec is unchanged
@pytest.mark.parametrize("name", sorted(GOLDEN))
def test_discover_hf_builds_the_same_spec(name):
    """discover_hf().to_spec(), field for field, against the family readers' golden."""
    assert dump(arch.discover_hf(case(name)).to_spec()) == GOLDEN[name]


@pytest.mark.parametrize("name", sorted(GOLDEN))
def test_load_spec_still_yields_the_same_spec(name):
    """load_spec (each family's from_hf, now delegating to arch) is unchanged too."""
    assert dump(load_spec(case(name))) == GOLDEN[name]


# ---------------------------------------------------------------- the description itself
FLAGS = [
    # name,    family,   template,        qk_norm, window, softcap, act
    ("qwen3", "qwen3", "dense", True, 0, 0.0, "silu"),
    ("llama", "llama", "dense", False, 0, 0.0, "silu"),
    ("lfm2", "lfm2", "conv", False, 0, 0.0, "silu"),
    ("qwen35", "qwen35", "hybrid_linear", False, 0, 0.0, "silu"),
    ("gemma4", "gemma4", "dense", False, 512, 30.0, "gelu_tanh"),
]


@pytest.mark.parametrize("name,family,template,qk,window,softcap,act", FLAGS)
def test_flags(name, family, template, qk, window, softcap, act):
    """The common core and the flags the report reads (caps.py / templates.py)."""
    a = arch.discover_hf(FIX / name)
    assert (a.family, a.template) == (family, template)
    assert (a.qk_norm, a.window, a.softcap, a.act) == (qk, window, softcap, act)
    assert a.attn_bias is False
    assert a.layers > 0 and a.hidden > 0 and a.vocab > 0
    assert a.eos and all(isinstance(e, int) for e in a.eos)


def test_core_matches_the_family_spec():
    """head_dim, n_q, n_kv, ffn and vocab are the Spec's own (Gemma 4's ffn is per layer)."""
    for name in ("qwen3", "llama", "lfm2", "qwen35", "gemma4"):
        a = arch.discover_hf(FIX / name)
        s = a.to_spec()
        assert (a.hidden, a.n_q, a.n_kv, a.head_dim, a.vocab) == \
            (s.hidden, s.n_q, s.n_kv, s.head_dim, s.vocab)
        assert a.ffn == (s.ffn if isinstance(s.ffn, int) else next(f for f in s.ffn if f))
        want = len(s.kinds) if hasattr(s, "kinds") else s.layers
        assert a.layers == want


def test_templates_are_the_runtimes():
    """Every template names a module the dispatch could import (templates.py, phase 4)."""
    assert arch.TEMPLATE == {"qwen3": "dense", "llama": "dense", "gemma4": "dense",
                             "lfm2": "conv", "qwen35": "hybrid_linear"}
    assert set(arch.SPEC_CLASS.values()) == {"qwen3", "lfm2", "qwen35", "gemma4"}


# ---------------------------------------------------------------- the rejections stay
def _variant(tmp_path, name, **changes):
    c = json.loads((FIX / name / "config.json").read_text())
    c.update(changes)
    (tmp_path / "config.json").write_text(json.dumps(c))
    return tmp_path


def test_qwen3_still_refuses_a_sliding_window(tmp_path):
    from opentpu.llm import caps
    p = _variant(tmp_path, "qwen3", use_sliding_window=True)
    assert "window" in caps.check(arch.discover_hf(p)).missing
    with pytest.raises(ValueError, match="sliding-window"):
        load_spec(p)


def test_qwen3_still_refuses_attention_bias(tmp_path):
    from opentpu.llm import caps
    p = _variant(tmp_path, "qwen3", attention_bias=True)
    assert "attn_bias" in caps.check(arch.discover_hf(p)).missing
    with pytest.raises(ValueError, match="attention biases"):
        load_spec(p)


def test_llama_still_refuses_biases(tmp_path):
    from opentpu.llm import caps
    p = _variant(tmp_path, "llama", mlp_bias=True)
    assert "attn_bias" in caps.check(arch.discover_hf(p)).missing
    with pytest.raises(ValueError, match="biases are not supported"):
        load_spec(p)


def test_gemma4_still_refuses_another_activation(tmp_path):
    from opentpu.llm import caps
    p = _variant(tmp_path, "gemma4", hidden_activation="silu")
    assert "act" in caps.check(arch.discover_hf(p)).unsupported
    with pytest.raises(ValueError, match="not gelu_tanh"):
        load_spec(p)


def test_unknown_model_type(tmp_path):
    from opentpu.llm import caps
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "not_a_model"}))
    assert "template" in caps.check(arch.discover_hf(tmp_path)).unsupported
    with pytest.raises(ValueError, match="is not supported"):
        load_spec(tmp_path)


def test_a_family_refuses_another_family_config():
    """Spec.from_hf keeps its family: qwen3.Spec.from_hf on an LFM2 config is an error, not
    an LFM2 Spec."""
    from opentpu.llm.qwen3 import Spec

    with pytest.raises(ValueError, match="not a Qwen3 checkpoint"):
        Spec.from_hf(FIX / "lfm2")
