"""Composable token and position embedding stack for ALVIS."""
from __future__ import annotations
import math
import torch
from torch import nn
from .embeddings import TokenEmbedding
from .positional_encoding import LearnedPositionalEncoding, SinusoidalPositionalEncoding


class EmbeddingLayer(nn.Module):
    """Compose token vectors, absolute positions, padding handling and dropout.

    attention_mask uses True for real tokens and False for padding. If omitted,
    padding positions are inferred from pad_token_id.
    """
    def __init__(
        self, vocab_size: int, d_model: int, max_seq_len: int,
        pad_token_id: int = 0, dropout: float = 0.1,
        position_embedding_type: str = "learned",
        scale_token_embeddings: bool = False,
    ) -> None:
        super().__init__()
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in the range [0, 1).")
        if position_embedding_type not in {"learned", "sinusoidal"}:
            raise ValueError("position_embedding_type must be 'learned' or 'sinusoidal'.")
        self.d_model = d_model
        self.pad_token_id = pad_token_id
        self.scale_token_embeddings = scale_token_embeddings
        self.token_embeddings = TokenEmbedding(vocab_size, d_model, pad_token_id)
        position_class = LearnedPositionalEncoding if position_embedding_type == "learned" else SinusoidalPositionalEncoding
        self.position_embeddings = position_class(max_seq_len, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self, input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if input_ids.ndim != 2:
            raise ValueError("input_ids must have shape (batch, sequence).")
        if input_ids.shape[1] == 0:
            raise ValueError("input_ids must contain at least one token.")
        if attention_mask is None:
            attention_mask = input_ids.ne(self.pad_token_id)
        elif attention_mask.shape != input_ids.shape:
            raise ValueError("attention_mask must have the same shape as input_ids.")
        elif attention_mask.dtype != torch.bool:
            raise TypeError("attention_mask must be boolean (True means a real token).")
        hidden = self.token_embeddings(input_ids)
        if self.scale_token_embeddings:
            hidden = hidden * math.sqrt(self.d_model)
        hidden = self.position_embeddings(hidden, position_ids)
        hidden = hidden.masked_fill(~attention_mask.unsqueeze(-1), 0.0)
        return self.dropout(hidden)
