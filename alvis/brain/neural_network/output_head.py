"""Validated vocabulary projection that produces next-token logits."""
from __future__ import annotations

from torch import nn
import torch


class LanguageModelHead(nn.Module):
    """Project final hidden states into the tokenizer vocabulary."""

    def __init__(self, d_model: int, vocab_size: int, bias: bool = False) -> None:
        super().__init__()
        for name, value in (("d_model", d_model), ("vocab_size", vocab_size)):
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer.")
        if not isinstance(bias, bool):
            raise TypeError("bias must be a boolean.")
        self.d_model = d_model
        self.vocab_size = vocab_size
        self.projection = nn.Linear(d_model, vocab_size, bias=bias)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if hidden_states.ndim < 2 or hidden_states.shape[-1] != self.d_model:
            raise ValueError("hidden_states must have at least 2 dimensions and end in d_model.")
        if not hidden_states.is_floating_point():
            raise TypeError("hidden_states must have a floating-point dtype.")
        return self.projection(hidden_states)
