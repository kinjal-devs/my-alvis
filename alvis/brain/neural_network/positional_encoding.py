"""Absolute positional encoding strategies for ALVIS."""
from __future__ import annotations
import math
import torch
from torch import nn


def _sinusoidal_table(length: int, d_model: int, *, device=None) -> torch.Tensor:
    positions = torch.arange(length, dtype=torch.float32, device=device).unsqueeze(1)
    dimensions = torch.arange(d_model, dtype=torch.float32, device=device).unsqueeze(0)
    rates = torch.exp((2 * torch.floor(dimensions / 2) / d_model) * -math.log(10000.0))
    angles = positions * rates
    table = torch.empty(length, d_model, dtype=torch.float32, device=device)
    table[:, 0::2] = torch.sin(angles[:, 0::2])
    table[:, 1::2] = torch.cos(angles[:, 1::2])
    return table.unsqueeze(0)


class LearnedPositionalEncoding(nn.Module):
    """Trainable absolute position embeddings; cannot extrapolate untrained rows."""
    def __init__(self, max_seq_len: int, d_model: int) -> None:
        super().__init__()
        if max_seq_len <= 0 or d_model <= 0:
            raise ValueError("max_seq_len and d_model must be positive.")
        self.max_seq_len, self.d_model = max_seq_len, d_model
        self.position_embeddings = nn.Embedding(max_seq_len, d_model)
        nn.init.normal_(self.position_embeddings.weight, mean=0.0, std=0.02)

    def forward(self, hidden_states: torch.Tensor, position_ids: torch.Tensor | None = None) -> torch.Tensor:
        if hidden_states.ndim != 3:
            raise ValueError("hidden_states must have shape (batch, sequence, features).")
        batch, length, features = hidden_states.shape
        if features != self.d_model:
            raise ValueError(f"Expected hidden size {self.d_model}, got {features}.")
        if length > self.max_seq_len:
            raise ValueError(f"Sequence length {length} exceeds max_seq_len={self.max_seq_len}.")
        if position_ids is None:
            position_ids = torch.arange(length, device=hidden_states.device).unsqueeze(0).expand(batch, -1)
        else:
            if position_ids.shape != (batch, length):
                raise ValueError("position_ids must have shape (batch, sequence).")
            if position_ids.dtype not in (torch.int32, torch.int64):
                raise TypeError("position_ids must contain integer positions.")
            position_ids = position_ids.to(device=hidden_states.device, dtype=torch.long)
        if position_ids.numel() and (torch.any(position_ids < 0) or torch.any(position_ids >= self.max_seq_len)):
            raise ValueError("position_ids contains an out-of-range position.")
        return hidden_states + self.position_embeddings(position_ids)


class SinusoidalPositionalEncoding(nn.Module):
    """Deterministic sinusoidal positions, safely extendable without new weights."""
    def __init__(self, max_seq_len: int, d_model: int) -> None:
        super().__init__()
        if max_seq_len <= 0 or d_model <= 0:
            raise ValueError("max_seq_len and d_model must be positive.")
        self.max_seq_len, self.d_model = max_seq_len, d_model
        self.register_buffer("position_table", _sinusoidal_table(max_seq_len, d_model), persistent=True)

    def extend(self, new_max_seq_len: int) -> None:
        """Extend the deterministic table; no learned parameters are fabricated."""
        if isinstance(new_max_seq_len, bool) or not isinstance(new_max_seq_len, int):
            raise TypeError("new_max_seq_len must be an integer.")
        if new_max_seq_len <= self.max_seq_len:
            raise ValueError("new_max_seq_len must exceed the current limit.")
        self.position_table = _sinusoidal_table(
            new_max_seq_len, self.d_model, device=self.position_table.device
        )
        self.max_seq_len = new_max_seq_len

    def forward(self, hidden_states: torch.Tensor, position_ids: torch.Tensor | None = None) -> torch.Tensor:
        if hidden_states.ndim != 3:
            raise ValueError("hidden_states must have shape (batch, sequence, features).")
        batch, length, features = hidden_states.shape
        if features != self.d_model:
            raise ValueError(f"Expected hidden size {self.d_model}, got {features}.")
        if length > self.max_seq_len:
            raise ValueError(f"Sequence length {length} exceeds max_seq_len={self.max_seq_len}.")
        if position_ids is None:
            positions = self.position_table[:, :length, :]
        else:
            if position_ids.shape != (batch, length):
                raise ValueError("position_ids must have shape (batch, sequence).")
            if position_ids.dtype not in (torch.int32, torch.int64):
                raise TypeError("position_ids must contain integer positions.")
            position_ids = position_ids.to(device=hidden_states.device, dtype=torch.long)
            if position_ids.numel() and (torch.any(position_ids < 0) or torch.any(position_ids >= self.max_seq_len)):
                raise ValueError("position_ids contains an out-of-range position.")
            positions = self.position_table[0].index_select(0, position_ids.reshape(-1)).view(batch, length, self.d_model)
        return hidden_states + positions.to(device=hidden_states.device, dtype=hidden_states.dtype)
