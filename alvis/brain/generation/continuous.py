"""Continuous token-level batching with dynamic request slot refill.

This reference executor prioritizes correctness and request isolation. It
recomputes active contexts each step; KV-cache slot packing is a future backend.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import torch
from torch import nn

from .config import GenerationConfig
from .sampling import apply_repetition_penalty, select_next_token


@dataclass
class ContinuousGenerationRequest:
    """One independently configured prompt submitted to a continuous batch."""
    request_id: str
    input_ids: torch.Tensor
    config: GenerationConfig


@torch.inference_mode()
def generate_continuous_batch(
    model: nn.Module,
    requests: Iterable[ContinuousGenerationRequest],
    *,
    max_batch_size: int,
) -> dict[str, torch.Tensor]:
    """Run independent requests with per-token batch refill.

    Requests are admitted FIFO. Every decode step batches all currently active
    requests; completed requests release their slots immediately, and queued
    requests enter at the next step. Different prompt lengths are right-padded
    with the model's configured PAD ID. Each request retains its own sampling
    seed, stopping condition, and generated output.
    """
    if isinstance(max_batch_size, bool) or not isinstance(max_batch_size, int) or max_batch_size <= 0:
        raise ValueError("max_batch_size must be a positive integer.")
    if not isinstance(model, nn.Module) or not hasattr(model, "config"):
        raise TypeError("model must be a configured torch.nn.Module.")
    model_config = model.config
    queue = list(requests)
    seen: set[str] = set()
    for request in queue:
        if not isinstance(request, ContinuousGenerationRequest):
            raise TypeError("requests must contain ContinuousGenerationRequest objects.")
        if not request.request_id or request.request_id in seen:
            raise ValueError("request IDs must be non-empty and unique.")
        seen.add(request.request_id)
        ids = request.input_ids
        if not isinstance(ids, torch.Tensor) or ids.ndim != 2 or ids.shape[0] != 1 or ids.shape[1] == 0:
            raise ValueError("each input_ids must have shape (1, non-empty sequence).")
        if ids.dtype not in (torch.int32, torch.int64):
            raise TypeError("input_ids must contain integer token IDs.")
        if ids.device != next(model.parameters()).device:
            raise ValueError("all request prompts must be on the model's device.")
        if torch.any(ids < 0) or torch.any(ids >= model_config.vocab_size):
            raise ValueError("a prompt contains a token outside the model vocabulary.")
        if ids.shape[1] > model_config.max_seq_len:
            raise ValueError("a prompt exceeds the model context window.")
        if request.config.eos_token_id is not None and request.config.eos_token_id >= model_config.vocab_size:
            raise ValueError("eos_token_id is outside the model vocabulary.")

    results: dict[str, torch.Tensor] = {}
    active: list[dict] = []
    cursor = 0
    was_training = model.training
    model.eval()
    try:
        while cursor < len(queue) or active:
            while cursor < len(queue) and len(active) < max_batch_size:
                request = queue[cursor]
                cursor += 1
                seed = request.config.seed
                rng = None
                if seed is not None:
                    rng = torch.Generator(device=request.input_ids.device).manual_seed(seed)
                if request.config.max_new_tokens == 0:
                    results[request.request_id] = request.input_ids.clone()
                    continue
                active.append({
                    "request": request,
                    "tokens": request.input_ids.clone(),
                    "rng": rng,
                    "remaining": request.config.max_new_tokens,
                })
            if not active:
                continue

            device = active[0]["tokens"].device
            pad_id = model_config.pad_token_id
            contexts = [entry["tokens"][:, -model_config.max_seq_len:] for entry in active]
            width = max(x.shape[1] for x in contexts)
            batch_ids = torch.full((len(active), width), pad_id, dtype=torch.long, device=device)
            batch_mask = torch.zeros((len(active), width), dtype=torch.bool, device=device)
            for row, context in enumerate(contexts):
                length = context.shape[1]
                batch_ids[row, :length] = context[0]
                batch_mask[row, :length] = True
            position_ids = batch_mask.long().cumsum(-1).sub(1).clamp_min(0)
            logits = model(batch_ids, attention_mask=batch_mask, position_ids=position_ids)["logits"]
            last_positions = batch_mask.long().sum(-1) - 1
            row_logits = logits[torch.arange(len(active), device=device), last_positions]

            still_active: list[dict] = []
            for row, entry in enumerate(active):
                request = entry["request"]
                cfg = request.config
                history = entry["tokens"][:, -model_config.max_seq_len:]
                next_logits = apply_repetition_penalty(
                    row_logits[row:row + 1], history, cfg.repetition_penalty
                )
                token = select_next_token(
                    next_logits, temperature=cfg.temperature, top_k=cfg.top_k,
                    top_p=cfg.top_p, generator=entry["rng"],
                )
                entry["tokens"] = torch.cat((entry["tokens"], token), dim=1)
                entry["remaining"] -= 1
                is_eos = cfg.eos_token_id is not None and int(token.item()) == cfg.eos_token_id
                if entry["remaining"] <= 0 or is_eos:
                    results[request.request_id] = entry["tokens"]
                else:
                    still_active.append(entry)
            active = still_active
        return results
    finally:
        model.train(was_training)
