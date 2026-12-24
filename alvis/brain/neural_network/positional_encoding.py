"""Learned absolute positional embeddings."""
from __future__ import annotations
import torch
from torch import nn

class LearnedPositionalEncoding(nn.Module):
    def __init__(self, max_seq_len: int, d_model: int) -> None:
        super().__init__()
        if max_seq_len <= 0 or d_model <= 0:
            raise ValueError("max_seq_len and d_model must be positive.")
        self.max_seq_len = max_seq_len
        self.position_embeddings = nn.Embedding(max_seq_len, d_model)
        nn.init.normal_(self.position_embeddings.weight, mean=0.0, std=0.02)

    def forward(self, hidden_states: torch.Tensor, position_ids: torch.Tensor | None = None) -> torch.Tensor:
        if hidden_states.ndim != 3:
            raise ValueError("hidden_states must have shape (batch, sequence, features).")
        batch_size, sequence_length, _ = hidden_states.shape
        if sequence_length > self.max_seq_len:
            raise ValueError(f"Sequence length {sequence_length} exceeds max_seq_len={self.max_seq_len}.")
        if position_ids is None:
            position_ids = torch.arange(sequence_length, device=hidden_states.device).unsqueeze(0).expand(batch_size, -1)
        elif position_ids.shape != (batch_size, sequence_length):
            raise ValueError("position_ids must have shape (batch, sequence).")
        elif position_ids.dtype not in (torch.int32, torch.int64):
            raise TypeError("position_ids must contain integer positions.")
        position_ids = position_ids.to(device=hidden_states.device, dtype=torch.long)
        if position_ids.numel() and (torch.any(position_ids < 0) or torch.any(position_ids >= self.max_seq_len)):
            raise ValueError("position_ids contains an out-of-range position.")
        return hidden_states + self.position_embeddings(position_ids)
