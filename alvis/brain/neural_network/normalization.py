"""Validated normalization layer factory for ALVIS Transformer blocks."""
from __future__ import annotations

import math

from torch import nn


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
