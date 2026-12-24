"""Validated configuration for the ALVIS decoder-only Transformer."""
from __future__ import annotations
from dataclasses import dataclass


@dataclass
class TransformerConfig:
    vocab_size: int
    d_model: int = 128
    n_heads: int = 4
    n_layers: int = 4
    d_ff: int | None = None
    max_seq_len: int = 512
    dropout: float = 0.1
    layer_norm_eps: float = 1e-5
    pad_token_id: int = 0
    tie_word_embeddings: bool = True
    position_embedding_type: str = "learned"
    scale_token_embeddings: bool = False

    def __post_init__(self) -> None:
        for name in ("vocab_size", "d_model", "n_heads", "n_layers", "max_seq_len"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer.")
        if self.d_model % self.n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads.")
        if self.d_ff is None:
            self.d_ff = 4 * self.d_model
        if isinstance(self.d_ff, bool) or not isinstance(self.d_ff, int) or self.d_ff <= 0:
            raise ValueError("d_ff must be a positive integer.")
        if not isinstance(self.dropout, (int, float)) or isinstance(self.dropout, bool) or not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in the range [0, 1).")
        if not isinstance(self.layer_norm_eps, (int, float)) or isinstance(self.layer_norm_eps, bool) or self.layer_norm_eps <= 0:
            raise ValueError("layer_norm_eps must be positive.")
        if isinstance(self.pad_token_id, bool) or not isinstance(self.pad_token_id, int) or not 0 <= self.pad_token_id < self.vocab_size:
            raise ValueError("pad_token_id must be a valid vocabulary ID.")
        if not isinstance(self.tie_word_embeddings, bool):
            raise ValueError("tie_word_embeddings must be a boolean.")
        if self.position_embedding_type not in {"learned", "sinusoidal"}:
            raise ValueError("position_embedding_type must be 'learned' or 'sinusoidal'.")
        if not isinstance(self.scale_token_embeddings, bool):
            raise ValueError("scale_token_embeddings must be a boolean.")
