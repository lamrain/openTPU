"""Template -> runtime module (L1.5, memo/L1_5_DESIGN.md sections 7 and 9).

`ArchSpec.template` is the runtime family ('dense', 'conv', 'hybrid_linear', 'vision');
this module is the only place that maps it to an implementation module, so `load_spec` no
longer dispatches by model_type with an if/elif chain.

    match(spec)        ArchSpec -> the runtime module (imported lazily)
    build(spec, path)  ArchSpec -> its Spec, using the template's runtime entry (vision) or
                       the already-discovered `extra['spec']` kwargs
"""
from __future__ import annotations

import importlib
import types

# Stage 3 keeps the shared dense primitives in qwen3.py (no dense.py rename): the 'dense'
# template therefore names .qwen3, used by Qwen3 and the Llama-likes.
TEMPLATES = {
    "dense": ".qwen3",
    "conv": ".lfm2",
    "hybrid_linear": ".qwen35",
    "vision": ".minicpmv",
}


def runtime_name(template: str) -> str:
    """The relative module name of a template, or ValueError for an unknown template."""
    try:
        return TEMPLATES[template]
    except KeyError:
        raise ValueError(f"no runtime template {template!r}: one of {', '.join(TEMPLATES)}")


def match(a) -> types.ModuleType:
    """The runtime module for an ArchSpec (or a template name)."""
    name = a if isinstance(a, str) else a.template
    mod = runtime_name(name)
    return importlib.import_module(mod, __package__)


def build(a, path):
    """The checkpoint's Spec through its template runtime.

    ArchSpec.to_spec() rebuilds the Spec from the config-only kwargs for the five LLM
    families; the vision template (MiniCPM-V) wraps its language-model Spec with the vision
    tower, which the runtime's Spec.from_hf adds.
    """
    mod = match(a)
    if a.template == "vision":
        return mod.Spec.from_hf(path)
    return a.to_spec()
