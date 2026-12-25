"""Pre-normalized decoder Transformer block with explicit residual modules."""
from __future__ import annotations

import torch
from torch import nn

from .attention import CausalSelfAttention
from .feed_forward import FeedForward
from .normalization import make_layer_norm
from .residual import ResidualAdd


class TransformerBlock(nn.Module):
    """One pre-norm decoder block: causal attention, then position-wise MLP."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int,
                 dropout: float = 0.1, layer_norm_eps: float = 1e-5,
                 sliding_window_size: int | None = None) -> None:
        super().__init__()
        self.d_model = d_model
        self.attention_norm = make_layer_norm(d_model, layer_norm_eps)
        self.attention = CausalSelfAttention(d_model, n_heads, dropout,
                                             sliding_window_size=sliding_window_size)
        self.attention_residual = ResidualAdd()
        self.feed_forward_norm = make_layer_norm(d_model, layer_norm_eps)
        self.feed_forward = FeedForward(d_model, d_ff, dropout)
        self.feed_forward_residual = ResidualAdd()

    def forward(self, hidden_states: torch.Tensor,
                attention_mask: torch.Tensor | None = None,
                past_key_value: tuple[torch.Tensor, torch.Tensor] | None = None,
                use_cache: bool = False):
        if hidden_states.ndim != 3 or hidden_states.shape[-1] != self.d_model:
            raise ValueError("hidden_states must have shape (batch, sequence, d_model).")
        if hidden_states.shape[0] == 0 or hidden_states.shape[1] == 0:
            raise ValueError("hidden_states must have non-empty batch and sequence dimensions.")
        if not hidden_states.is_floating_point():
            raise TypeError("hidden_states must have a floating-point dtype.")
        if attention_mask is not None:
            if attention_mask.shape != (hidden_states.shape[0], (past_key_value[0].shape[-2] if past_key_value is not None else 0) + hidden_states.shape[1]):
                raise ValueError("attention_mask must cover past and current sequence positions.")
            if attention_mask.dtype != torch.bool:
                raise TypeError("attention_mask must be boolean (True means a real token).")
        attention_result = self.attention(self.attention_norm(hidden_states), attention_mask, past_key_value, use_cache)
        if use_cache:
            attended, present = attention_result
        else:
            attended, present = attention_result, None
        hidden_states = self.attention_residual(hidden_states, attended)
        feed_forward = self.feed_forward(self.feed_forward_norm(hidden_states))
        output = self.feed_forward_residual(hidden_states, feed_forward)
        return (output, present) if use_cache else output
