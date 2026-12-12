"""Run the example PyTorch MLP on the openTPU ISA simulator and compare with CPU."""
from __future__ import annotations

import argparse

import numpy as np
import torch
import torch.nn as nn

from . import language as ol
from .isasim import Config
from .kernels.lib import silu
from .runtime import Input, Output, Weight, launch


class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(512, 1024)
        self.act = nn.SiLU()
        self.fc2 = nn.Linear(1024, 512)

    def forward(self, x):
        return self.fc2(self.act(self.fc1(x)))


@ol.jit
def mlp_kernel(x, w1, b1, w2, b2, out):
    h = ol.dot(ol.load(x), w1) + ol.load(b1)[None, :]
    h = silu(h)
    y = ol.dot(h, w2) + ol.load(b2)[None, :]
    ol.store(out, y)


def _numpy(tensor: torch.Tensor) -> np.ndarray:
    return tensor.detach().cpu().contiguous().numpy()


def run_isa(model: MLP, x: torch.Tensor) -> torch.Tensor:
    cfg = Config(D=128, MCOLS=4, ACT_BLOCKS=128, TMEM_WORDS=1 << 16,
                 IMEM_WORDS=1 << 14, DRAM_BYTES=1 << 22, LANES=8)
    result = launch(
        mlp_kernel,
        cfg,
        backend="isa",
        x=Input(_numpy(x)),
        w1=Weight(_numpy(model.fc1.weight), fmt="int8"),
        b1=Input(_numpy(model.fc1.bias)),
        w2=Weight(_numpy(model.fc2.weight), fmt="int8"),
        b2=Input(_numpy(model.fc2.bias)),
        out=Output((x.shape[0], model.fc2.out_features)),
    )
    return torch.from_numpy(result.outputs["out"])


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("isa",), default="isa")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--rtol", type=float, default=0.05)
    parser.add_argument("--atol", type=float, default=0.05)
    args = parser.parse_args(argv)

    torch.manual_seed(args.seed)
    model = MLP().eval()
    x = torch.randn(1, 512)
    with torch.no_grad():
        cpu = model(x)
        actual = run_isa(model, x)

    diff = actual - cpu
    max_abs = diff.abs().max().item()
    rel_l2 = (torch.linalg.vector_norm(diff) /
              torch.linalg.vector_norm(cpu).clamp_min(torch.finfo(cpu.dtype).tiny)).item()
    passed = torch.allclose(actual, cpu, rtol=args.rtol, atol=args.atol)
    print(f"backend: {args.backend}")
    print("weight format: int8")
    print(f"max absolute error: {max_abs:.6g}")
    print(f"relative L2 error: {rel_l2:.6g}")
    print(f"comparison: {'PASS' if passed else 'FAIL'} "
          f"(rtol={args.rtol:g}, atol={args.atol:g})")
    if not passed:
        index = int(diff.abs().reshape(-1).argmax())
        print(f"largest mismatch at flattened index {index}: "
              f"ISA={actual.reshape(-1)[index].item():.7g}, "
              f"CPU={cpu.reshape(-1)[index].item():.7g}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())