"""Validated normalization layers for Transformer blocks."""
from __future__ import annotations

import math

import torch
from torch import nn, Tensor


class RMSNorm(nn.Module):
    """Root-mean-square normalization over the final hidden dimension."""

    def __init__(self, d_model: int, eps: float = 1e-6,
                 elementwise_affine: bool = True) -> None:
        super().__init__()
        if isinstance(d_model, bool) or not isinstance(d_model, int) or d_model <= 0:
            raise ValueError("d_model must be a positive integer.")
        if (isinstance(eps, bool) or not isinstance(eps, (int, float))
                or not math.isfinite(eps) or eps <= 0):
            raise ValueError("eps must be a finite positive number.")
        if not isinstance(elementwise_affine, bool):
            raise TypeError("elementwise_affine must be a boolean.")
        self.d_model = d_model
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(d_model)) if elementwise_affine else None

    def forward(self, value: Tensor) -> Tensor:
        if value.ndim == 0 or value.shape[-1] != self.d_model:
            raise ValueError("input final dimension must equal d_model.")
        if not value.is_floating_point():
            raise TypeError("input must have a floating-point dtype.")
        compute_dtype = torch.float32 if value.dtype in (torch.float16, torch.bfloat16) else value.dtype
        work = value.to(compute_dtype)
        normalized = work * torch.rsqrt(work.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        normalized = normalized.to(value.dtype)
        if self.weight is not None:
            normalized = normalized * self.weight.to(value.dtype)
        return normalized


def make_rms_norm(d_model: int, eps: float = 1e-6,
                  elementwise_affine: bool = True) -> RMSNorm:
    """Create RMSNorm over the final hidden dimension."""
    return RMSNorm(d_model, eps=eps, elementwise_affine=elementwise_affine)


def make_layer_norm(d_model: int, eps: float = 1e-5,
                    elementwise_affine: bool = True) -> nn.LayerNorm:
    """Create a LayerNorm over the final hidden dimension."""
    if isinstance(d_model, bool) or not isinstance(d_model, int) or d_model <= 0:
        raise ValueError("d_model must be a positive integer.")
    if (isinstance(eps, bool) or not isinstance(eps, (int, float))
            or not math.isfinite(eps) or eps <= 0):
        raise ValueError("eps must be a finite positive number.")
    if not isinstance(elementwise_affine, bool):
        raise TypeError("elementwise_affine must be a boolean.")
    return nn.LayerNorm(d_model, eps=float(eps), elementwise_affine=elementwise_affine)
