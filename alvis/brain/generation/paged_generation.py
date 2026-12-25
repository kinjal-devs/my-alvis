"""Paged-cache autoregressive generation for single-sequence inference."""
from __future__ import annotations

import torch
from torch import nn

from .config import GenerationConfig
from .paged_cache import PagedKVCache
from .sampling import apply_repetition_penalty, select_next_token


@torch.inference_mode()
def generate_paged(
    model: nn.Module,
    input_ids: torch.Tensor,
    cache: PagedKVCache,
    config: GenerationConfig | None = None,
    *,
    sequence_id: str = "default",
) -> torch.Tensor:
    """Generate using fixed-page K/V storage instead of concatenating cache tensors.

    The model attention API currently consumes contiguous past K/V tensors, so
    each decode step gathers a sequence's pages before attention. Writes remain
    page-backed and the cache lifecycle is caller-owned. This is a functional
    integration/reference backend, not yet a zero-copy paged-attention kernel.
    """
    config = config or GenerationConfig()
    if not isinstance(sequence_id, str) or not sequence_id:
        raise ValueError("sequence_id must be a non-empty string.")
    if not getattr(model, "supports_kv_cache", False):
        raise TypeError("model must support incremental KV caching.")
    if not isinstance(input_ids, torch.Tensor) or input_ids.ndim != 2 or input_ids.shape[0] != 1 or input_ids.shape[1] == 0:
        raise ValueError("input_ids must have shape (1, non-empty sequence).")
    if input_ids.dtype not in (torch.int32, torch.int64):
        raise TypeError("input_ids must contain integer token IDs.")
    model_config = model.config
    if input_ids.device != next(model.parameters()).device:
        raise ValueError("input_ids must be on the model device.")
    if torch.any(input_ids < 0) or torch.any(input_ids >= model_config.vocab_size):
        raise ValueError("input_ids contains an ID outside the model vocabulary.")
    if input_ids.shape[1] > model_config.max_seq_len:
        raise ValueError("prompt exceeds the model context window.")
    if config.eos_token_id is not None and config.eos_token_id >= model_config.vocab_size:
        raise ValueError("eos_token_id is outside the model vocabulary.")
    if cache.num_layers != model_config.n_layers or cache.num_heads != model_config.n_heads:
        raise ValueError("paged cache layer/head dimensions do not match the model.")
    if cache.head_dim != model_config.d_model // model_config.n_heads:
        raise ValueError("paged cache head_dim does not match the model.")
    if cache.device != input_ids.device:
        raise ValueError("paged cache and input_ids must be on the same device.")
    if cache.dtype != next(model.parameters()).dtype:
        raise ValueError("paged cache dtype must match model parameters.")

    if config.max_new_tokens == 0:
        return input_ids.clone()
    cache.release(sequence_id)
    tokens = input_ids.clone()
    generator = None
    if config.seed is not None:
        generator = torch.Generator(device=input_ids.device).manual_seed(config.seed)
    was_training = model.training
    model.eval()
    try:
        context = tokens[:, -model_config.max_seq_len:]
        positions = torch.arange(context.shape[1], device=input_ids.device).unsqueeze(0)
        output = model(context, position_ids=positions, use_cache=True)
        for layer, (key, value) in enumerate(output["past_key_values"]):
            cache.append(layer, [sequence_id], key, value)
        next_logits = output["logits"][:, -1, :]
        for _ in range(config.max_new_tokens):
            adjusted = apply_repetition_penalty(
                next_logits, tokens[:, -model_config.max_seq_len:], config.repetition_penalty
            )
            token = select_next_token(
                adjusted, temperature=config.temperature, top_k=config.top_k,
                top_p=config.top_p, generator=generator,
            )
            tokens = torch.cat((tokens, token), dim=1)
            if config.eos_token_id is not None and int(token.item()) == config.eos_token_id:
                break
            if tokens.shape[1] >= model_config.max_seq_len:
                cache.release(sequence_id)
                context = tokens[:, -model_config.max_seq_len:]
                positions = torch.arange(context.shape[1], device=input_ids.device).unsqueeze(0)
                output = model(context, position_ids=positions, use_cache=True)
                for layer, (key, value) in enumerate(output["past_key_values"]):
                    cache.append(layer, [sequence_id], key, value)
                next_logits = output["logits"][:, -1, :]
                continue
            past = tuple(cache.get(layer, sequence_id) for layer in range(cache.num_layers))
            cache_length = cache.sequence_length(sequence_id, 0)
            position = torch.tensor([[cache_length]], device=input_ids.device)
            mask = torch.ones((1, cache_length + 1), dtype=torch.bool, device=input_ids.device)
            output = model(
                token, attention_mask=mask, position_ids=position,
                past_key_values=past, use_cache=True,
            )
            for layer, (key, value) in enumerate(output["past_key_values"]):
                cache.append(layer, [sequence_id], key[..., -1:, :], value[..., -1:, :])
            next_logits = output["logits"][:, -1, :]
        return tokens
    except BaseException:
        cache.release(sequence_id)
        raise
    finally:
        model.train(was_training)
