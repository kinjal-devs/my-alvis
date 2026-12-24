"""Multi-head causal self-attention with optional padding masks."""
from __future__ import annotations
import math
import torch
from torch import nn
from torch.nn import functional as F

class CausalSelfAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1, bias: bool = True) -> None:
        super().__init__()
        if d_model <= 0 or n_heads <= 0 or d_model % n_heads:
            raise ValueError("d_model must be positive and divisible by n_heads.")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in the range [0, 1).")
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=bias)
        self.output_projection = nn.Linear(d_model, d_model, bias=bias)
        self.attention_dropout = nn.Dropout(dropout)
        self.residual_dropout = nn.Dropout(dropout)

    def forward(self, hidden_states: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        if hidden_states.ndim != 3 or hidden_states.shape[-1] != self.d_model:
            raise ValueError("hidden_states must have shape (batch, sequence, d_model).")
        batch_size, sequence_length, _ = hidden_states.shape
        qkv = self.qkv(hidden_states).view(batch_size, sequence_length, 3, self.n_heads, self.head_dim)
        query, key, value = qkv.unbind(dim=2)
        query = query.transpose(1, 2)
        key = key.transpose(1, 2)
        value = value.transpose(1, 2)
        scores = (query @ key.transpose(-2, -1)) / math.sqrt(self.head_dim)

        causal_mask = torch.triu(
            torch.ones(sequence_length, sequence_length, dtype=torch.bool, device=hidden_states.device),
            diagonal=1,
        )
        scores = scores.masked_fill(causal_mask, torch.finfo(scores.dtype).min)

        if attention_mask is not None:
            if attention_mask.shape != (batch_size, sequence_length):
                raise ValueError("attention_mask must have shape (batch, sequence).")
            if attention_mask.dtype != torch.bool:
                raise TypeError("attention_mask must be a boolean tensor (True means keep).")
            key_is_padding = ~attention_mask.to(device=hidden_states.device)
            scores = scores.masked_fill(key_is_padding[:, None, None, :], torch.finfo(scores.dtype).min)

        weights = F.softmax(scores.float(), dim=-1).to(dtype=value.dtype)
        weights = self.attention_dropout(weights)
        attended = (weights @ value).transpose(1, 2).contiguous().view(batch_size, sequence_length, self.d_model)
        return self.residual_dropout(self.output_projection(attended))
