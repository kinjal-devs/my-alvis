"""Numerically stable multi-head causal self-attention for ALVIS."""
from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F


class CausalSelfAttention(nn.Module):
    """Decoder self-attention with boolean padding masks.

    attention_mask has shape (batch, sequence) and uses True for real tokens.
    Future positions and padding keys are never visible. Padding query outputs
    are zeroed so they cannot carry misleading activations into later blocks.
    """

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1,
                 bias: bool = True, sliding_window_size: int | None = None) -> None:
        super().__init__()
        if isinstance(d_model, bool) or not isinstance(d_model, int) or d_model <= 0:
            raise ValueError("d_model must be a positive integer.")
        if (isinstance(n_heads, bool) or not isinstance(n_heads, int)
                or n_heads <= 0 or d_model % n_heads):
            raise ValueError("n_heads must be positive and divide d_model.")
        if (isinstance(dropout, bool) or not isinstance(dropout, (int, float))
                or not math.isfinite(dropout) or not 0.0 <= dropout < 1.0):
            raise ValueError("dropout must be finite and in the range [0, 1).")
        if not isinstance(bias, bool):
            raise TypeError("bias must be a boolean.")
        if sliding_window_size is not None and (
            isinstance(sliding_window_size, bool) or not isinstance(sliding_window_size, int)
            or sliding_window_size <= 0
        ):
            raise ValueError("sliding_window_size must be a positive integer or None.")

        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.sliding_window_size = sliding_window_size
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=bias)
        self.output_projection = nn.Linear(d_model, d_model, bias=bias)
        self.attention_dropout = float(dropout)
        self.residual_dropout = nn.Dropout(float(dropout))

    def _attention(self, query: torch.Tensor, key: torch.Tensor,
                   value: torch.Tensor, allowed: torch.Tensor) -> torch.Tensor:
        """Use PyTorch SDPA, with a stable math fallback for older runtimes."""
        dropout_p = self.attention_dropout if self.training else 0.0
        sdpa = getattr(F, "scaled_dot_product_attention", None)
        if sdpa is not None:
            return sdpa(query, key, value, attn_mask=allowed,
                        dropout_p=dropout_p, is_causal=False)

        scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(self.head_dim)
        scores = scores.masked_fill(~allowed, torch.finfo(scores.dtype).min)
        softmax_dtype = (torch.float32 if scores.dtype in (torch.float16, torch.bfloat16)
                         else scores.dtype)
        weights = F.softmax(scores.to(softmax_dtype), dim=-1).to(value.dtype)
        weights = F.dropout(weights, p=dropout_p, training=self.training)
        return torch.matmul(weights, value)

    def forward(self, hidden_states: torch.Tensor,
                attention_mask: torch.Tensor | None = None,
                past_key_value: tuple[torch.Tensor, torch.Tensor] | None = None,
                use_cache: bool = False):
        if hidden_states.ndim != 3 or hidden_states.shape[-1] != self.d_model:
            raise ValueError("hidden_states must have shape (batch, sequence, d_model).")
        if not hidden_states.is_floating_point():
            raise TypeError("hidden_states must have a floating-point dtype.")

        batch_size, sequence_length, _ = hidden_states.shape
        past_length = 0
        if past_key_value is not None:
            past_key, past_value = past_key_value
            if past_key.ndim != 4 or past_value.shape != past_key.shape:
                raise ValueError("past key/value must have matching four-dimensional shapes.")
            if past_key.shape[:2] != (batch_size, self.n_heads) or past_key.shape[-1] != self.head_dim:
                raise ValueError("past key/value shape is incompatible with this attention layer.")
            if past_key.device != hidden_states.device or past_key.dtype != hidden_states.dtype:
                raise ValueError("past key/value device and dtype must match hidden states.")
            past_length = past_key.shape[-2]
        total_length = past_length + sequence_length
        if batch_size == 0 or sequence_length == 0:
            raise ValueError("hidden_states must have non-empty batch and sequence dimensions.")

        query_is_valid = None
        if attention_mask is not None:
            if attention_mask.shape != (batch_size, total_length):
                raise ValueError("attention_mask must cover (batch, past_length + sequence_length).")
            if attention_mask.dtype != torch.bool:
                raise TypeError("attention_mask must be boolean (True means a real token).")
            key_is_valid = attention_mask.to(device=hidden_states.device)
            query_is_valid = key_is_valid[:, -sequence_length:]
            if torch.any(~key_is_valid.any(dim=1)):
                raise ValueError("Each batch row must contain at least one unmasked token.")

        qkv = self.qkv(hidden_states).reshape(
            batch_size, sequence_length, 3, self.n_heads, self.head_dim
        )
        query, key, value = qkv.unbind(dim=2)
        query, key, value = (tensor.transpose(1, 2) for tensor in (query, key, value))
        if past_key_value is not None:
            key = torch.cat((past_key, key), dim=-2)
            value = torch.cat((past_value, value), dim=-2)
        present = (key, value) if use_cache else None

        query_positions = past_length + torch.arange(sequence_length, device=hidden_states.device)
        key_positions = torch.arange(total_length, device=hidden_states.device)
        causal_allowed = key_positions[None, :] <= query_positions[:, None]
        if self.sliding_window_size is not None:
            distance = query_positions[:, None] - key_positions[None, :]
            causal_allowed = causal_allowed & (distance < self.sliding_window_size)
        allowed = causal_allowed[None, None, :, :]

        if query_is_valid is not None:
            allowed = allowed & key_is_valid[:, None, None, :]
            # Padded queries get a harmless self-only row, then are zeroed below.
            padding_queries = ~query_is_valid
            diagonal = (key_positions[None, :] == query_positions[:, None])[None, None, :, :]
            allowed = allowed | (padding_queries[:, None, :, None] & diagonal)

        attended = self._attention(query, key, value, allowed)
        attended = attended.transpose(1, 2).contiguous().reshape(
            batch_size, sequence_length, self.d_model
        )
        output = self.residual_dropout(self.output_projection(attended))
        if query_is_valid is not None:
            output = output * query_is_valid.unsqueeze(-1).to(output.dtype)
        return (output, present) if use_cache else output
