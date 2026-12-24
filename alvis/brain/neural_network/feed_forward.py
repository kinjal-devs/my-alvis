"""Validated position-wise feed-forward network used inside Transformer blocks."""
from __future__ import annotations

import math

import torch
from torch import nn


class FeedForward(nn.Module):
    """Two-projection GELU MLP with activation and output dropout."""

    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1,
                 bias: bool = True) -> None:
        super().__init__()
        for name, value in (("d_model", d_model), ("d_ff", d_ff)):
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer.")
        if (isinstance(dropout, bool) or not isinstance(dropout, (int, float))
                or not math.isfinite(dropout) or not 0.0 <= dropout < 1.0):
            raise ValueError("dropout must be finite and in the range [0, 1).")
        if not isinstance(bias, bool):
            raise TypeError("bias must be a boolean.")

        self.d_model = d_model
        self.d_ff = d_ff
        self.input_projection = nn.Linear(d_model, d_ff, bias=bias)
        self.activation = nn.GELU()
        self.activation_dropout = nn.Dropout(float(dropout))
        self.output_projection = nn.Linear(d_ff, d_model, bias=bias)
        self.dropout = nn.Dropout(float(dropout))

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if hidden_states.ndim < 2 or hidden_states.shape[-1] != self.d_model:
            raise ValueError("hidden_states must have at least 2 dimensions and end in d_model.")
        if not hidden_states.is_floating_point():
            raise TypeError("hidden_states must have a floating-point dtype.")
        hidden_states = self.input_projection(hidden_states)
        hidden_states = self.activation_dropout(self.activation(hidden_states))
        return self.dropout(self.output_projection(hidden_states))
