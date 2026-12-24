"""Learned token embeddings compatible with the ALVIS tokenizer IDs."""
from __future__ import annotations
import torch
from torch import nn

class TokenEmbedding(nn.Module):
    def __init__(self, vocab_size: int, d_model: int, pad_token_id: int = 0) -> None:
        super().__init__()
        if vocab_size <= 0 or d_model <= 0:
            raise ValueError("vocab_size and d_model must be positive.")
        if not 0 <= pad_token_id < vocab_size:
            raise ValueError("pad_token_id must be inside the vocabulary.")
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.pad_token_id = pad_token_id
        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=pad_token_id)
        nn.init.normal_(self.embedding.weight, mean=0.0, std=0.02)
        with torch.no_grad():
            self.embedding.weight[pad_token_id].zero_()
        self.embedding.weight.register_hook(self._mask_padding_gradient)

    def _mask_padding_gradient(self, gradient: torch.Tensor) -> torch.Tensor:
        gradient = gradient.clone()
        gradient[self.pad_token_id].zero_()
        return gradient

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        if input_ids.dtype not in (torch.int32, torch.int64):
            raise TypeError("input_ids must contain integer token IDs.")
        if input_ids.ndim != 2:
            raise ValueError("input_ids must have shape (batch, sequence).")
        if input_ids.numel() and (torch.any(input_ids < 0) or torch.any(input_ids >= self.vocab_size)):
            raise ValueError("input_ids contains an ID outside the configured vocabulary.")
        return self.embedding(input_ids)
