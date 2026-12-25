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

    supports_kv_cache = True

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
                             config.dropout, config.layer_norm_eps,
                             config.sliding_window_size)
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

    def extend_context_window(self, new_max_seq_len: int) -> None:
        """Extend a sinusoidal-position model's configured sequence limit.

        Learned absolute embeddings are deliberately rejected: adding random,
        untrained position rows would not constitute valid context extension.
        This changes positional capacity, not the model's learned long-context
        competence; extended lengths still require training and evaluation.
        """
        if isinstance(new_max_seq_len, bool) or not isinstance(new_max_seq_len, int):
            raise TypeError("new_max_seq_len must be an integer.")
        if new_max_seq_len <= self.config.max_seq_len:
            raise ValueError("new_max_seq_len must exceed the current max_seq_len.")
        if self.config.position_embedding_type != "sinusoidal":
            raise ValueError(
                "context extension requires sinusoidal positions; learned positions cannot be extrapolated."
            )
        self.position_embeddings.extend(new_max_seq_len)
        self.config.max_seq_len = new_max_seq_len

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
                position_ids: torch.Tensor | None = None,
                past_key_values: tuple[tuple[torch.Tensor, torch.Tensor], ...] | None = None,
                use_cache: bool = False
                ) -> dict[str, torch.Tensor | tuple | None]:
        if input_ids.dtype not in (torch.int32, torch.int64):
            raise TypeError("input_ids must contain integer token IDs.")
        if input_ids.ndim != 2:
            raise ValueError("input_ids must have shape (batch, sequence).")
        if input_ids.shape[1] == 0:
            raise ValueError("input_ids must contain at least one token.")
        past_length = 0
        if past_key_values is not None:
            if len(past_key_values) != len(self.blocks):
                raise ValueError("past_key_values must contain one entry per decoder block.")
            if past_key_values:
                past_length = past_key_values[0][0].shape[-2]
                if any(pair[0].shape[-2] != past_length for pair in past_key_values):
                    raise ValueError("All layer caches must have the same sequence length.")
        if past_length + input_ids.shape[1] > self.config.max_seq_len:
            raise ValueError("Cached input plus current tokens exceeds configured max_seq_len.")
        if labels is not None and (past_key_values is not None or use_cache):
            raise ValueError("labels/loss cannot be combined with cached inference.")
        if input_ids.numel() and (torch.any(input_ids < 0)
                                  or torch.any(input_ids >= self.config.vocab_size)):
            raise ValueError("input_ids contains an ID outside the configured vocabulary.")

        if attention_mask is None:
            current_valid = input_ids.ne(self.config.pad_token_id)
            if past_length:
                attention_mask = torch.cat((torch.ones((input_ids.shape[0], past_length), dtype=torch.bool, device=input_ids.device), current_valid), dim=1)
            else:
                attention_mask = current_valid
        else:
            if attention_mask.shape != (input_ids.shape[0], past_length + input_ids.shape[1]):
                raise ValueError("attention_mask must cover past and current input positions.")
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

        if position_ids is None and past_length:
            position_ids = torch.arange(past_length, past_length + input_ids.shape[1], device=input_ids.device).unsqueeze(0).expand(input_ids.shape[0], -1)
        current_mask = attention_mask[:, -input_ids.shape[1]:]
        hidden_states = self.embedding(input_ids, current_mask, position_ids)
        presents = []
        for index, block in enumerate(self.blocks):
            layer_past = None if past_key_values is None else past_key_values[index]
            if use_cache:
                hidden_states, present = block(hidden_states, attention_mask, layer_past, True)
                presents.append(present)
            else:
                hidden_states = block(hidden_states, attention_mask, layer_past, False)
        logits = self.output_head(self.final_norm(hidden_states))

        loss = None
        if labels is not None:
            targets = labels[:, 1:].long().clone()
            targets.masked_fill_(~attention_mask[:, 1:], -100)
            loss = F.cross_entropy(
                logits[:, :-1, :].contiguous().view(-1, self.config.vocab_size),
                targets.contiguous().view(-1), ignore_index=-100,
            )
        result = {"logits": logits, "loss": loss}
        if use_cache:
            result["past_key_values"] = tuple(presents)
        return result

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 32,
        eos_token_id: int | None = None,
        *,
        attention_mask: torch.Tensor | None = None,
        temperature: float = 0.0,
        top_k: int | None = None,
        top_p: float = 1.0,
        repetition_penalty: float = 1.0,
        seed: int | None = None,
    ) -> torch.Tensor:
        """Generate token IDs with greedy or configurable sampling decoding.

        For the full configuration-object API, use
        :func:`alvis.brain.generation.generate`.
        """
        from ..generation import GenerationConfig, generate

        settings = GenerationConfig(
            max_new_tokens=max_new_tokens,
            eos_token_id=eos_token_id,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
            seed=seed,
        )
        return generate(self, input_ids, settings, attention_mask=attention_mask)
