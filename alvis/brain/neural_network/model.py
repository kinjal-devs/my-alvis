"""Decoder-only ALVIS Transformer language model."""
from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

from .config import TransformerConfig
from .embedding_layer import EmbeddingLayer
from .transformer_block import TransformerBlock
from .normalization import make_layer_norm
from .output_head import LanguageModelHead


class ALVISTransformerLM(nn.Module):
    """GPT-style decoder-only model using the exact ALVIS tokenizer IDs.

    Architecture: token/position embeddings -> N pre-norm decoder blocks ->
    final normalization -> vocabulary projection.
    """

    def __init__(self, config: TransformerConfig) -> None:
        super().__init__()
        self.config = config
        self.embedding = EmbeddingLayer(
            vocab_size=config.vocab_size, d_model=config.d_model,
            max_seq_len=config.max_seq_len, pad_token_id=config.pad_token_id,
            dropout=config.dropout,
            position_embedding_type=config.position_embedding_type,
            scale_token_embeddings=config.scale_token_embeddings,
        )
        self.blocks = nn.ModuleList([
            TransformerBlock(config.d_model, config.n_heads, config.d_ff,
                             config.dropout, config.layer_norm_eps)
            for _ in range(config.n_layers)
        ])
        self.final_norm = make_layer_norm(config.d_model, config.layer_norm_eps)
        self.output_head = LanguageModelHead(config.d_model, config.vocab_size)

        self.apply(self._initialize_weights)
        if config.scale_residual_projections:
            self._initialize_residual_projections()
        with torch.no_grad():
            self.token_embeddings.embedding.weight[config.pad_token_id].zero_()
        if config.tie_word_embeddings:
            self.output_head.projection.weight = self.token_embeddings.embedding.weight

    @property
    def token_embeddings(self) -> nn.Module:
        """Compatibility access to the token lookup table."""
        return self.embedding.token_embeddings

    @property
    def position_embeddings(self) -> nn.Module:
        """Compatibility access to the configured positional encoder."""
        return self.embedding.position_embeddings

    def _initialize_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=self.config.initializer_range)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=self.config.initializer_range)

    def _initialize_residual_projections(self) -> None:
        """Scale residual-branch output projections for deeper decoder stacks."""
        residual_std = self.config.initializer_range / math.sqrt(2 * self.config.n_layers)
        with torch.no_grad():
            for block in self.blocks:
                nn.init.normal_(block.attention.output_projection.weight,
                                mean=0.0, std=residual_std)
                nn.init.normal_(block.feed_forward.output_projection.weight,
                                mean=0.0, std=residual_std)

    def forward(self, input_ids: torch.Tensor,
                attention_mask: torch.Tensor | None = None,
                labels: torch.Tensor | None = None,
                position_ids: torch.Tensor | None = None
                ) -> dict[str, torch.Tensor | None]:
        if input_ids.dtype not in (torch.int32, torch.int64):
            raise TypeError("input_ids must contain integer token IDs.")
        if input_ids.ndim != 2:
            raise ValueError("input_ids must have shape (batch, sequence).")
        if input_ids.shape[1] == 0:
            raise ValueError("input_ids must contain at least one token.")
        if input_ids.shape[1] > self.config.max_seq_len:
            raise ValueError("Input sequence exceeds configured max_seq_len.")
        if input_ids.numel() and (torch.any(input_ids < 0)
                                  or torch.any(input_ids >= self.config.vocab_size)):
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

        if labels is not None:
            if labels.shape != input_ids.shape:
                raise ValueError("labels must have the same shape as input_ids.")
            if labels.dtype not in (torch.int32, torch.int64):
                raise TypeError("labels must contain integer token IDs.")
            if labels.shape[1] < 2:
                raise ValueError("At least two positions are required to compute next-token loss.")

        hidden_states = self.embedding(input_ids, attention_mask, position_ids)
        for block in self.blocks:
            hidden_states = block(hidden_states, attention_mask)
        logits = self.output_head(self.final_norm(hidden_states))

        loss = None
        if labels is not None:
            targets = labels[:, 1:].long().clone()
            targets.masked_fill_(~attention_mask[:, 1:], -100)
            loss = F.cross_entropy(
                logits[:, :-1, :].contiguous().view(-1, self.config.vocab_size),
                targets.contiguous().view(-1), ignore_index=-100,
            )
        return {"logits": logits, "loss": loss}

    @torch.no_grad()
    def generate(self, input_ids: torch.Tensor, max_new_tokens: int = 32,
                 eos_token_id: int | None = None) -> torch.Tensor:
        """Greedy autoregressive generation; intentionally simple, without KV caching."""
        if (isinstance(max_new_tokens, bool) or not isinstance(max_new_tokens, int)
                or max_new_tokens < 0):
            raise ValueError("max_new_tokens must be a non-negative integer.")
        if eos_token_id is not None and (
            isinstance(eos_token_id, bool) or not isinstance(eos_token_id, int)
            or not 0 <= eos_token_id < self.config.vocab_size
        ):
            raise ValueError("eos_token_id must be a valid vocabulary ID.")
        was_training = self.training
        self.eval()
        try:
            generated = input_ids
            for _ in range(max_new_tokens):
                context = generated[:, -self.config.max_seq_len:]
                logits = self(context)["logits"]
                next_token = logits[:, -1, :].argmax(dim=-1, keepdim=True)
                generated = torch.cat((generated, next_token), dim=1)
                if eos_token_id is not None and torch.all(next_token == eos_token_id):
                    break
            return generated
        finally:
            self.train(was_training)
