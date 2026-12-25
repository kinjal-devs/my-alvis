"""Portable reference INT4 weight-only quantization for Linear layers.

Weights are symmetrically quantized per output channel to signed 4-bit values,
packed two values per byte. Dequantization occurs at each forward call; this
reduces checkpoint/weight storage, not necessarily latency.
"""
from __future__ import annotations

import copy
import torch
from torch import nn
from torch.nn import functional as F


def _pack_int4(values: torch.Tensor) -> torch.Tensor:
    values = values.to(torch.int16).clamp(-8, 7)
    encoded = (values & 0x0F).to(torch.uint8).reshape(-1)
    if encoded.numel() % 2:
        encoded = F.pad(encoded, (0, 1))
    return encoded[0::2] | (encoded[1::2] << 4)


def _unpack_int4(packed: torch.Tensor, count: int) -> torch.Tensor:
    low = (packed & 0x0F).to(torch.int8)
    high = ((packed >> 4) & 0x0F).to(torch.int8)
    values = torch.stack((low, high), dim=1).reshape(-1)[:count]
    return torch.where(values >= 8, values - 16, values)


class Int4Linear(nn.Module):
    """Linear layer with packed signed INT4 weights and per-output scales."""
    def __init__(self, linear: nn.Linear) -> None:
        super().__init__()
        if not isinstance(linear, nn.Linear):
            raise TypeError("linear must be nn.Linear.")
        weight = linear.weight.detach().to(device="cpu", dtype=torch.float32)
        max_abs = weight.abs().amax(dim=1).clamp_min(torch.finfo(torch.float32).eps)
        scales = max_abs / 7.0
        quantized = torch.round(weight / scales[:, None]).clamp(-8, 7).to(torch.int8)
        self.in_features = linear.in_features
        self.out_features = linear.out_features
        self.register_buffer("packed_weight", _pack_int4(quantized))
        self.register_buffer("scales", scales)
        if linear.bias is None:
            self.register_buffer("bias", None)
        else:
            self.register_buffer("bias", linear.bias.detach().to(device="cpu", dtype=torch.float32).clone())

    def dequantized_weight(self, *, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        values = _unpack_int4(self.packed_weight, self.out_features * self.in_features)
        return (values.reshape(self.out_features, self.in_features).to(device=device, dtype=torch.float32)
                * self.scales.to(device=device)[:, None]).to(dtype=dtype)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        weight = self.dequantized_weight(device=inputs.device, dtype=inputs.dtype)
        bias = None if self.bias is None else self.bias.to(device=inputs.device, dtype=inputs.dtype)
        return F.linear(inputs, weight, bias)


def quantize_int4_weight_only(module: nn.Module) -> nn.Module:
    """Return an independent CPU copy with Linear modules replaced by INT4 layers."""
    if not isinstance(module, nn.Module):
        raise TypeError("module must be a torch.nn.Module.")
    result = copy.deepcopy(module).cpu().eval()

    def replace(parent: nn.Module) -> None:
        for name, child in list(parent.named_children()):
            if isinstance(child, nn.Linear):
                setattr(parent, name, Int4Linear(child))
            else:
                replace(child)

    replace(result)
    return result
