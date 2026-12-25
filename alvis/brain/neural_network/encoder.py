"""Bidirectional Transformer encoder for ALVIS representations."""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import nn

from .embedding_layer import EmbeddingLayer
from .feed_forward import FeedForward
from .normalization import make_layer_norm


@dataclass
class EncoderConfig:
    """Configuration for a bidirectional encoder stack.

    The encoder shares tokenizer IDs and embedding conventions with the
    decoder, but its attention is non-causal and can use both left and right
    context. It is a separate representation model, not a replacement for
    the autoregressive language-model decoder.
    """

    vocab_size: int
    d_model: int = 128
    n_heads: int = 4
    n_layers: int = 4
    d_ff: int | None = None
    max_seq_len: int = 512
    dropout: float = 0.1
    layer_norm_eps: float = 1e-5
    pad_token_id: int = 0
    position_embedding_type: str = "learned"
    scale_token_embeddings: bool = False
    initializer_range: float = 0.02

    def __post_init__(self) -> None:
        for name in ("vocab_size", "d_model", "n_heads", "n_layers", "max_seq_len"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer.")
        if self.d_model % self.n_heads:
            raise ValueError("d_model must be divisible by n_heads.")
        if self.d_ff is None:
            self.d_ff = 4 * self.d_model
        if isinstance(self.d_ff, bool) or not isinstance(self.d_ff, int) or self.d_ff <= 0:
            raise ValueError("d_ff must be a positive integer.")
        if (isinstance(self.dropout, bool) or not isinstance(self.dropout, (int, float))
                or not math.isfinite(self.dropout) or not 0 <= self.dropout < 1):
            raise ValueError("dropout must be finite and in [0, 1).")
        if (isinstance(self.layer_norm_eps, bool) or not isinstance(self.layer_norm_eps, (int, float))
                or not math.isfinite(self.layer_norm_eps) or self.layer_norm_eps <= 0):
            raise ValueError("layer_norm_eps must be finite and positive.")
        if (isinstance(self.initializer_range, bool) or not isinstance(self.initializer_range, (int, float))
                or not math.isfinite(self.initializer_range) or self.initializer_range <= 0):
            raise ValueError("initializer_range must be finite and positive.")
        if isinstance(self.pad_token_id, bool) or not isinstance(self.pad_token_id, int):
            raise ValueError("pad_token_id must be an integer.")
        if not 0 <= self.pad_token_id < self.vocab_size:
            raise ValueError("pad_token_id must be a valid vocabulary ID.")
        if self.position_embedding_type not in {"learned", "sinusoidal"}:
            raise ValueError("position_embedding_type must be 'learned' or 'sinusoidal'.")
        if not isinstance(self.scale_token_embeddings, bool):
            raise ValueError("scale_token_embeddings must be a boolean.")


class EncoderSelfAttention(nn.Module):
    """Bidirectional multi-head self-attention with padding-key masking."""

    def __init__(self, d_model: int, n_heads: int, dropout: float) -> None:
        super().__init__()
        self.d_model = d_model
        self.attention = nn.MultiheadAttention(
            embed_dim=d_model, num_heads=n_heads, dropout=dropout, batch_first=True
        )
        self.output_dropout = nn.Dropout(dropout)

    def forward(self, hidden_states: torch.Tensor,
                attention_mask: torch.Tensor) -> torch.Tensor:
        if hidden_states.ndim != 3 or hidden_states.shape[-1] != self.d_model:
            raise ValueError("hidden_states must have shape (batch, sequence, d_model).")
        if attention_mask.shape != hidden_states.shape[:2] or attention_mask.dtype != torch.bool:
            raise ValueError("attention_mask must be boolean with shape (batch, sequence).")
        attended, _ = self.attention(
            hidden_states, hidden_states, hidden_states,
            key_padding_mask=~attention_mask, need_weights=False,
        )
        return self.output_dropout(attended)


class EncoderBlock(nn.Module):
    """Pre-norm bidirectional attention + GELU MLP with residual paths."""

    def __init__(self, config: EncoderConfig) -> None:
        super().__init__()
        self.d_model = config.d_model
        self.attention_norm = make_layer_norm(config.d_model, config.layer_norm_eps)
        self.attention = EncoderSelfAttention(config.d_model, config.n_heads, config.dropout)
        self.feed_forward_norm = make_layer_norm(config.d_model, config.layer_norm_eps)
        self.feed_forward = FeedForward(config.d_model, config.d_ff, config.dropout)

    def forward(self, hidden_states: torch.Tensor,
                attention_mask: torch.Tensor) -> torch.Tensor:
        keep = attention_mask.unsqueeze(-1)
        hidden_states = hidden_states + self.attention(
            self.attention_norm(hidden_states), attention_mask
        )
        hidden_states = hidden_states.masked_fill(~keep, 0.0)
        hidden_states = hidden_states + self.feed_forward(
            self.feed_forward_norm(hidden_states)
        )
        return hidden_states.masked_fill(~keep, 0.0)


class ALVISEncoder(nn.Module):
    """Stacked bidirectional Transformer encoder producing contextual vectors.

    Input IDs use the same vocabulary mapping as ALVIS's decoder. The boolean
    attention mask uses True for real tokens and False for padding. Each real
    token can attend to every other real token, including tokens to its right.
    """

    def __init__(self, config: EncoderConfig) -> None:
        super().__init__()
        self.config = config
        self.embedding = EmbeddingLayer(
            vocab_size=config.vocab_size,
            d_model=config.d_model,
            max_seq_len=config.max_seq_len,
            pad_token_id=config.pad_token_id,
            dropout=config.dropout,
            position_embedding_type=config.position_embedding_type,
            scale_token_embeddings=config.scale_token_embeddings,
        )
        self.blocks = nn.ModuleList([EncoderBlock(config) for _ in range(config.n_layers)])
        self.final_norm = make_layer_norm(config.d_model, config.layer_norm_eps)
        self.apply(self._initialize_weights)
        with torch.no_grad():
            self.embedding.token_embeddings.embedding.weight[config.pad_token_id].zero_()

    def _initialize_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.MultiheadAttention):
            if module.in_proj_weight is not None:
                nn.init.normal_(module.in_proj_weight, mean=0.0, std=self.config.initializer_range)
            if module.in_proj_bias is not None:
                nn.init.zeros_(module.in_proj_bias)
        elif isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=self.config.initializer_range)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=self.config.initializer_range)

    def forward(self, input_ids: torch.Tensor,
                attention_mask: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        if input_ids.ndim != 2 or input_ids.shape[1] == 0:
            raise ValueError("input_ids must have non-empty shape (batch, sequence).")
        if input_ids.dtype not in (torch.int32, torch.int64):
            raise TypeError("input_ids must contain integer token IDs.")
        if input_ids.shape[1] > self.config.max_seq_len:
            raise ValueError("Input sequence exceeds configured max_seq_len.")
        if torch.any(input_ids < 0) or torch.any(input_ids >= self.config.vocab_size):
            raise ValueError("input_ids contains an ID outside the configured vocabulary.")
        if attention_mask is None:
            attention_mask = input_ids.ne(self.config.pad_token_id)
        else:
            if attention_mask.shape != input_ids.shape:
                raise ValueError("attention_mask must have the same shape as input_ids.")
            if attention_mask.dtype != torch.bool:
                raise TypeError("attention_mask must be boolean (True means a real token).")
            attention_mask = attention_mask.to(device=input_ids.device)
        if torch.any(~attention_mask.any(dim=1)):
            raise ValueError("Each batch row must contain at least one unmasked token.")

        hidden_states = self.embedding(input_ids, attention_mask)
        for block in self.blocks:
            hidden_states = block(hidden_states, attention_mask)
        hidden_states = self.final_norm(hidden_states)
        hidden_states = hidden_states.masked_fill(~attention_mask.unsqueeze(-1), 0.0)
        weights = attention_mask.unsqueeze(-1).to(hidden_states.dtype)
        pooled = (hidden_states * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1.0)
        return {
            "last_hidden_state": hidden_states,
            "pooled_output": pooled,
            "attention_mask": attention_mask,
        }
