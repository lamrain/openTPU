"""`otpu-check-model`: inspect a checkpoint's metadata and say whether openTPU can run it.

    otpu-check-model ~/models/Qwen4-7B
    otpu-check-model ~/models/Qwen4-7B --target ypcb-00338
    otpu-check-model ~/models/Qwen4-7B --dump-arch --json

Only config.json and generation_config.json are read: no weights, no torch, no forward. The
capability report comes from opentpu.llm.caps; --target adds the hardware mapping
(Spec.check(cfg)); --wformat checks the requested weight-format choice.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from pathlib import Path

from . import arch as A
from . import caps as C


def _jsonable(o):
    if dataclasses.is_dataclass(o):
        return {f.name: _jsonable(getattr(o, f.name)) for f in dataclasses.fields(o)}
    if isinstance(o, (tuple, list)):
        return [_jsonable(v) for v in o]
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (str, int, float, bool)) or o is None:
        return o
    return repr(o)


def _model_dir(name: str) -> Path:
    from . import model_dir as md
    p = Path(name).expanduser()
    return p if p.exists() else md(name)


def _tensors(model_dir: Path) -> tuple[list[str], int | None]:
    """(missing tensor names, tensor count) from a safetensors index when present.

    The family weight loaders own the exact expected-name mapping; at this metadata-only
    level we can report an index count, and only flag a missing index file's tensors if the
    checkpoint has no safetensors at all.
    """
    idx = model_dir / "model.safetensors.index.json"
    if idx.exists():
        try:
            wm = json.loads(idx.read_text()).get("weight_map", {})
            return [], len(wm)
        except (OSError, ValueError):
            return [], None
    files = list(model_dir.glob("*.safetensors"))
    if files:
        try:
            from safetensors import safe_open
            with safe_open(str(files[0]), framework="np") as f:
                return [], len(list(f.keys()))
        except Exception:
            return [], None
    return [], None


def inspect(model: str, target: str | None = None, wformat: str | None = None) -> dict:
    """Return the architecture, capability report and optional hardware check as plain data."""
    path = _model_dir(model)
    a = A.discover_hf(path)
    cfg = None
    if target:
        from .. import target as T
        cfg = T.config(target)
    missing, n_tensors = _tensors(path)
    rep = C.check(a, cfg, wformat=wformat, tensors_missing=missing)
    return {
        "model": str(path),
        "arch": _jsonable(a),
        "report": {
            "ok": rep.ok,
            "ready": rep.ready,
            "missing": rep.missing,
            "unsupported": rep.unsupported,
            "hw_bad": rep.hw_bad,
            "tensors_missing": rep.tensors_missing,
            "notes": rep.notes,
        },
        "tensors": n_tensors,
        "target": target,
        "wformat": wformat,
    }


def format_text(res: dict) -> str:
    a = res["arch"]
    r = res["report"]
    lines = []
    lines.append(
        f"ArchSpec   layers={a['layers']} hidden={a['hidden']} n_q={a['n_q']} "
        f"n_kv={a['n_kv']} head_dim={a['head_dim']} ffn={a['ffn']} vocab={a['vocab']}")
    lines.append(
        f"           family={a['family']} template={a['template']} act={a['act']} "
        f"qk_norm={a['qk_norm']} attn_bias={a['attn_bias']} window={a['window']} "
        f"rope={a['rope_scaling'] or 'default'}")
    lines.append("模板       " + (a["template"] or "(none)")
                 + ("  OK" if a["template"] else "  UNSUPPORTED"))
    total = len(r["ready"]) + len(r["missing"]) + len(r["unsupported"])
    lines.append(f"能力       {len(r['ready'])}/{total} Ready")
    rep = C.Report(ready=r["ready"], missing=r["missing"], unsupported=r["unsupported"],
                   hw_bad=r["hw_bad"], tensors_missing=r["tensors_missing"],
                   notes=r["notes"])
    for k in r["missing"]:
        c = C.CAPS.get(k)
        lines.append(f"           x {k:<14} Missing      {c.file}  {c.work}  {c.est}")
    for k in r["unsupported"]:
        lines.append(f"           x {k:<14} Unsupported  {C.detail(k, rep)}")
    if res.get("target"):
        if r["hw_bad"]:
            lines.append(f"硬件       Spec.check({res['target']}) 不通过")
            for m in r["hw_bad"]:
                lines.append(f"           x {m}")
        else:
            lines.append(f"硬件       Spec.check({res['target']}) 通过")
    else:
        lines.append("硬件       未检查（--target 指定目标后检查）")
    if res.get("tensors") is not None:
        lines.append(f"权重       safetensors index: {res['tensors']} 个张量")
    if r["ok"]:
        verdict = "可以运行"
    elif r["unsupported"] or r["hw_bad"]:
        verdict = "当前不支持"
    else:
        verdict = f"补 {len(r['missing'])} 项后可运行"
    lines.append(f"结论       {verdict}")
    return "\n".join(lines)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="otpu-check-model",
                                description="Check whether openTPU can run a model checkpoint")
    p.add_argument("model", help="checkpoint directory (or a short name from opentpu.llm.MODELS)")
    p.add_argument("--target", help="check the hardware mapping for this target (e.g. ypcb-00338)")
    p.add_argument("--wformat", help="check a weight-format choice: int8 | mix | fp4 ...")
    p.add_argument("--dump-arch", action="store_true", help="print the ArchSpec JSON")
    p.add_argument("--json", action="store_true", help="machine-readable JSON output")
    p.add_argument("--no-meta", action="store_true",
                   help="config-only (kept for compatibility; meta reflection is not implemented)")
    a = p.parse_args(argv)
    try:
        res = inspect(a.model, a.target, a.wformat)
    except (OSError, ValueError, KeyError, json.JSONDecodeError) as e:
        msg = f"otpu-check-model: {e}"
        if a.json:
            print(json.dumps({"error": str(e)}))
        else:
            print(msg, file=sys.stderr)
        return 2
    if a.dump_arch:
        print(json.dumps(res["arch"], indent=2))
    elif a.json:
        print(json.dumps(res, indent=2))
    else:
        print(format_text(res))
    return 0 if res["report"]["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
