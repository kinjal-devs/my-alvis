"""Batch-aware autoregressive generation with token streaming."""
from __future__ import annotations

import torch
from torch import nn
from .config import GenerationConfig
from .sampling import apply_repetition_penalty, select_next_token


def _validate_request(model, input_ids, config, attention_mask):
    model_config = getattr(model, "config", None)
    if model_config is None or not all(hasattr(model_config, name)
                                       for name in ("vocab_size", "max_seq_len", "pad_token_id")):
        raise TypeError("model must expose a Transformer-style config.")
    if not isinstance(input_ids, torch.Tensor):
        raise TypeError("input_ids must be a torch.Tensor.")
    if input_ids.dtype not in (torch.int32, torch.int64):
        raise TypeError("input_ids must contain integer token IDs.")
    if input_ids.ndim != 2 or input_ids.shape[0] == 0 or input_ids.shape[1] == 0:
        raise ValueError("input_ids must have non-empty (batch, sequence) dimensions.")
    if torch.any(input_ids < 0) or torch.any(input_ids >= model_config.vocab_size):
        raise ValueError("input_ids contains an ID outside the model vocabulary.")
    if attention_mask is None:
        attention_mask = input_ids.ne(model_config.pad_token_id)
    else:
        if attention_mask.shape != input_ids.shape:
            raise ValueError("attention_mask must have the same shape as input_ids.")
        if attention_mask.dtype != torch.bool:
            raise TypeError("attention_mask must be boolean.")
        attention_mask = attention_mask.to(device=input_ids.device)
    if torch.any(~attention_mask.any(dim=1)):
        raise ValueError("Each prompt must contain at least one unmasked token.")
    if config.eos_token_id is not None and config.eos_token_id >= model_config.vocab_size:
        raise ValueError("eos_token_id must be within the model vocabulary.")
    return model_config, attention_mask


def stream_generate(
    model: nn.Module,
    input_ids: torch.Tensor,
    config: GenerationConfig | None = None,
    attention_mask: torch.Tensor | None = None,
):
    """Yield one (batch, 1) token tensor per decoding step.

    Finished batch rows receive PAD while other rows continue. The generator
    restores the model's previous train/eval mode when exhausted or closed.
    """
    config = config or GenerationConfig()
    model_config, attention_mask = _validate_request(model, input_ids, config, attention_mask)
    generated = input_ids.clone()
    generated_mask = attention_mask.clone()
    finished = torch.zeros(input_ids.shape[0], dtype=torch.bool, device=input_ids.device)
    sampling_generator = None
    if config.seed is not None:
        sampling_generator = torch.Generator(device=input_ids.device)
        sampling_generator.manual_seed(config.seed)
    was_training = model.training
    model.eval()
    try:
        with torch.inference_mode():
            for _ in range(config.max_new_tokens):
                context_ids = generated[:, -model_config.max_seq_len:]
                context_mask = generated_mask[:, -model_config.max_seq_len:]
                position_ids = context_mask.long().cumsum(dim=-1).sub(1).clamp_min(0)
                logits_all = model(
                    context_ids,
                    attention_mask=context_mask,
                    position_ids=position_ids,
                )["logits"]
                last_positions = torch.arange(
                    context_mask.shape[1], device=context_mask.device
                ).expand_as(context_mask).masked_fill(~context_mask, -1).max(dim=1).values
                logits = logits_all[
                    torch.arange(context_ids.shape[0], device=context_ids.device),
                    last_positions,
                ]
                logits = apply_repetition_penalty(logits, context_ids, config.repetition_penalty)
                next_token = select_next_token(
                    logits, temperature=config.temperature, top_k=config.top_k,
                    top_p=config.top_p, generator=sampling_generator,
                )
                active = ~finished
                next_token = torch.where(
                    active[:, None], next_token,
                    torch.full_like(next_token, model_config.pad_token_id),
                )
                generated = torch.cat((generated, next_token), dim=1)
                generated_mask = torch.cat((generated_mask, active[:, None]), dim=1)
                if config.eos_token_id is not None:
                    finished = finished | (
                        active & next_token.squeeze(1).eq(config.eos_token_id)
                    )
                yield next_token
                if config.eos_token_id is not None and torch.all(finished):
                    break
    finally:
        model.train(was_training)


def generate(
    model: nn.Module,
    input_ids: torch.Tensor,
    config: GenerationConfig | None = None,
    attention_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Append generated IDs to a prompt tensor and return complete sequences."""
    tokens = list(stream_generate(model, input_ids, config, attention_mask))
    if not tokens:
        return input_ids.clone()
    return torch.cat((input_ids, *tokens), dim=1)
