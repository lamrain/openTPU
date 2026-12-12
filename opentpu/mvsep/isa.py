"""Hybrid CPU/ISA execution for TFC-TDF linear and convolution layers."""
from __future__ import annotations

import copy
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as functional

from opentpu import language as ol
from opentpu.isasim import Config
from opentpu.runtime import Input, Output, Weight, compile_kernel, run


@ol.jit
def _linear_kernel(x, weight, bias, out):
    value = ol.dot(ol.load(x), weight) + ol.load(bias)[None, :]
    ol.store(out, value)


class ISALinear(nn.Module):
    """An inference-only Linear: int8 MXU weights and activations, fp32 output."""

    def __init__(self, linear: nn.Linear):
        super().__init__()
        self.in_features = linear.in_features
        self.out_features = linear.out_features
        padded = (self.in_features + 127) // 128 * 128
        weight = linear.weight.detach().cpu().to(torch.float32).numpy()
        self.weight = np.pad(weight, ((0, 0), (0, padded - self.in_features)))
        self.bias = (linear.bias.detach().cpu().to(torch.float32).numpy().copy()
                     if linear.bias is not None else np.zeros(self.out_features, np.float32))
        self._programs = {}

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.device.type != "cpu" or x.dtype != torch.float32:
            raise ValueError("ISA linear requires a CPU float32 tensor")
        if x.requires_grad:
            raise ValueError("ISA linear supports inference only, not autograd")
        if x.ndim == 0 or x.shape[-1] != self.in_features:
            raise ValueError(f"expected last dimension {self.in_features}, got {tuple(x.shape)}")
        shape = (*x.shape[:-1], self.out_features)
        rows = x.detach().contiguous().numpy().reshape(-1, self.in_features)
        if len(rows) == 0:
            return torch.empty(shape, dtype=torch.float32)
        padded = self.weight.shape[1]
        image_bytes = max(1 << 20, 2 * (self.weight.size + 4 * (padded * 4 + self.out_features))
                          + 65536)
        cfg = Config(D=128, MCOLS=4, ACT_BLOCKS=max(128, padded // 128),
                     DRAM_BYTES=image_bytes)
        outputs = []
        for start in range(0, len(rows), cfg.MCOLS):
            part = rows[start:start + cfg.MCOLS]
            part = np.pad(part, ((0, 0), (0, padded - self.in_features)))
            source = Input(part)
            if len(part) not in self._programs:
                self._programs[len(part)] = compile_kernel(
                    _linear_kernel, cfg, x=source, weight=Weight(self.weight),
                    bias=Input(self.bias), out=Output((len(part), self.out_features)))
            compiled, images = self._programs[len(part)]
            image = images[0].copy()
            _, addr = compiled.layout.params["x"]
            data = np.ascontiguousarray(source.array).view(np.uint8).reshape(-1)
            image[addr:addr + data.size] = data
            result = run(compiled, [image], backend="isa")
            outputs.append(result.outputs["out"])
        return torch.from_numpy(np.concatenate(outputs).reshape(shape))


class ISAConv2d(nn.Module):
    """Conv2d with CPU unfold and ISA matrix multiplication."""

    def __init__(self, conv: nn.Conv2d):
        super().__init__()
        if conv.groups != 1 or conv.padding_mode != "zeros" or isinstance(conv.padding, str):
            raise ValueError("ISA Conv2d requires groups=1 and numeric zero padding")
        self.kernel_size, self.stride = conv.kernel_size, conv.stride
        self.padding, self.dilation = conv.padding, conv.dilation
        self.out_channels = conv.out_channels
        weight = conv.weight.detach().reshape(conv.out_channels, -1)
        self.linear = ISALinear(SimpleNamespace(in_features=weight.shape[1],
                                                out_features=conv.out_channels,
                                                weight=weight, bias=conv.bias))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4:
            raise ValueError("ISA Conv2d requires NCHW input")
        patches = functional.unfold(x, self.kernel_size, self.dilation, self.padding, self.stride)
        values = self.linear(patches.transpose(1, 2))
        height, width = x.shape[-2:]
        out_height = (height + 2 * self.padding[0] - self.dilation[0] *
                      (self.kernel_size[0] - 1) - 1) // self.stride[0] + 1
        out_width = (width + 2 * self.padding[1] - self.dilation[1] *
                     (self.kernel_size[1] - 1) - 1) // self.stride[1] + 1
        return values.transpose(1, 2).reshape(x.shape[0], self.out_channels, out_height, out_width)


class ISAConvTranspose2d(nn.Module):
    """ConvTranspose2d with ISA matrix multiplication and CPU fold."""

    def __init__(self, conv: nn.ConvTranspose2d):
        super().__init__()
        if conv.groups != 1 or conv.padding_mode != "zeros":
            raise ValueError("ISA ConvTranspose2d requires groups=1 and zero padding")
        self.kernel_size, self.stride = conv.kernel_size, conv.stride
        self.padding, self.dilation = conv.padding, conv.dilation
        self.output_padding = conv.output_padding
        self.out_channels = conv.out_channels
        weight = conv.weight.detach().permute(1, 2, 3, 0).reshape(-1, conv.in_channels)
        self.linear = ISALinear(SimpleNamespace(in_features=conv.in_channels,
                                                out_features=weight.shape[0],
                                                weight=weight, bias=None))
        self.bias = None if conv.bias is None else conv.bias.detach().cpu().clone()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4:
            raise ValueError("ISA ConvTranspose2d requires NCHW input")
        height, width = x.shape[-2:]
        values = self.linear(x.permute(0, 2, 3, 1).reshape(x.shape[0], height * width, -1))
        out_height = ((height - 1) * self.stride[0] - 2 * self.padding[0] +
                      self.dilation[0] * (self.kernel_size[0] - 1) + self.output_padding[0] + 1)
        out_width = ((width - 1) * self.stride[1] - 2 * self.padding[1] +
                     self.dilation[1] * (self.kernel_size[1] - 1) + self.output_padding[1] + 1)
        result = functional.fold(values.transpose(1, 2), (out_height, out_width), self.kernel_size,
                                 self.dilation, self.padding, self.stride)
        if self.bias is not None:
            result = result + self.bias[None, :, None, None]
        return result


def adapt_model(model: nn.Module, convolutions: bool = True) -> nn.Module:
    """Copy an eval-mode model and replace supported layers with ISA simulation."""
    if model.training:
        raise ValueError("call model.eval() before adapting for inference")
    adapted = copy.deepcopy(model)
    replacements = {nn.Linear: ISALinear}
    if convolutions:
        replacements.update({nn.Conv2d: ISAConv2d, nn.ConvTranspose2d: ISAConvTranspose2d})
    if type(adapted) in replacements:
        return replacements[type(adapted)](adapted).eval()
    for name, child in list(adapted.named_modules()):
        if type(child) in replacements:
            parent_name, _, leaf = name.rpartition(".")
            parent = adapted.get_submodule(parent_name) if parent_name else adapted
            setattr(parent, leaf, replacements[type(child)](child))
    return adapted.eval()


def adapt_linear_layers(model: nn.Module) -> nn.Module:
    """Copy an eval-mode model and replace only Linear layers."""
    return adapt_model(model, convolutions=False)