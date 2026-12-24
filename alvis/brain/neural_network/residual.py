"""Reusable residual addition for Transformer sublayers."""
from __future__ import annotations

import torch
from torch import nn


class ResidualAdd(nn.Module):
    """Add a sublayer result to its residual stream without changing shape."""

    def forward(self, residual: torch.Tensor, sublayer_output: torch.Tensor) -> torch.Tensor:
        if residual.shape != sublayer_output.shape:
            raise ValueError("residual and sublayer_output must have identical shapes.")
        if residual.device != sublayer_output.device:
            raise ValueError("residual and sublayer_output must be on the same device.")
        if residual.dtype != sublayer_output.dtype:
            raise TypeError("residual and sublayer_output must have the same dtype.")
        if not residual.is_floating_point() or not sublayer_output.is_floating_point():
            raise TypeError("residual tensors must use a floating-point dtype.")
        return residual + sublayer_output
