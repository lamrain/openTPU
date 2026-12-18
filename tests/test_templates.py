"""L1.5 phase 4 (memo/L1_5_DESIGN.md 7 and 9): ArchSpec.template -> runtime module, and
load_spec = discover_hf -> caps.require -> templates.build (no model_type if/elif chain)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from opentpu.llm import arch, caps, load_spec, templates

FIX = Path(__file__).resolve().parent / "fixtures" / "arch"


def test_templates_table_keeps_qwen3_name():
    assert templates.TEMPLATES == {
        "dense": ".qwen3", "conv": ".lfm2", "hybrid_linear": ".qwen35",
        "vision": ".minicpmv",
    }
    assert not (Path(__file__).resolve().parents[1] / "opentpu" / "llm" / "dense.py").exists()


@pytest.mark.parametrize("name,mod", [
    ("qwen3", "qwen3"), ("llama", "qwen3"), ("gemma4", "qwen3"),
    ("lfm2", "lfm2"), ("qwen35", "qwen35"),
])
def test_each_family_matches_its_runtime(name, mod):
    a = arch.discover_hf(FIX / name)
    m = templates.match(a)
    assert m.__name__ == f"opentpu.llm.{mod}"
    s = load_spec(FIX / name)
    assert s == a.to_spec()


def test_unknown_template_is_refused():
    with pytest.raises(ValueError, match="no runtime template"):
        templates.match("nope")


def test_minicpmv_is_the_vision_template(tmp_path):
    """model_type minicpmv4_7: language model from text_config (qwen35), template vision."""
    c = json.loads((FIX / "qwen35" / "config.json").read_text())
    top = {
        "architectures": ["MiniCPMV4_7ForConditionalGeneration"],
        "model_type": "minicpmv4_7",
        "tie_word_embeddings": False,
        "text_config": c,
        "insert_layer_id": 0,
        "downsample_mode": "16x",
        "vision_config": {
            "hidden_size": 128, "intermediate_size": 256, "num_hidden_layers": 2,
            "num_attention_heads": 2, "image_size": 56, "patch_size": 14,
            "model_type": "minicpmv4_7_vision",
        },
        "image_token_id": 248056, "image_start_id": 248078, "image_end_id": 248079,
        "slice_start_id": 248088, "slice_end_id": 248089, "newline_id": 198,
    }
    (tmp_path / "config.json").write_text(json.dumps(top))
    a = arch.discover_hf(tmp_path)
    assert a.family == "qwen35" and a.template == "vision"
    assert caps.check(a).ok
    m = templates.match(a)
    assert m.__name__.endswith(".minicpmv")
    s = load_spec(tmp_path)
    from opentpu.llm.minicpmv import Spec as MVSpec
    assert isinstance(s, MVSpec)
    assert s.vision.hidden == 128 and s.vision.heads == 2


def test_load_spec_still_refuses_capability_missing(tmp_path):
    c = json.loads((FIX / "qwen3" / "config.json").read_text())
    c["attention_bias"] = True
    (tmp_path / "config.json").write_text(json.dumps(c))
    with pytest.raises(ValueError, match="attention biases"):
        load_spec(tmp_path)
