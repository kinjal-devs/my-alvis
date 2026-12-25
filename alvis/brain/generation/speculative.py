"""Correctness-first speculative decoding for single-request generation."""
from __future__ import annotations

import torch
from torch import nn

from .config import GenerationConfig
from .sampling import apply_repetition_penalty, filter_logits


def _distribution(logits: torch.Tensor, config: GenerationConfig,
                  history: torch.Tensor) -> torch.Tensor:
    adjusted = apply_repetition_penalty(logits, history, config.repetition_penalty)
    if config.temperature == 0:
        probs = torch.zeros_like(adjusted, dtype=torch.float32)
        probs.scatter_(1, adjusted.argmax(dim=-1, keepdim=True), 1.0)
        return probs
    filtered = filter_logits(adjusted / config.temperature, config.top_k, config.top_p)
    return torch.softmax(filtered.float(), dim=-1)


def _last_logits(model: nn.Module, tokens: torch.Tensor) -> torch.Tensor:
    limit = model.config.max_seq_len
    context = tokens[:, -limit:]
    return model(context)["logits"][:, -1, :]


@torch.inference_mode()
def speculative_generate(
    target_model: nn.Module,
    draft_model: nn.Module,
    input_ids: torch.Tensor,
    config: GenerationConfig | None = None,
    *,
    draft_steps: int = 4,
) -> torch.Tensor:
    """Generate with rejection-sampled draft proposals (batch size one).

    The target evaluates all draft candidates in one forward pass. This
    correctness-first implementation uses full-context forwards (no KV cache
    reuse) and is intended as a reference algorithm, not a high-throughput
    serving implementation.
    """
    config = config or GenerationConfig()
    if not isinstance(input_ids, torch.Tensor) or input_ids.ndim != 2 or input_ids.shape[0] != 1 or input_ids.shape[1] == 0:
        raise ValueError("input_ids must have shape (1, non-empty sequence).")
    if input_ids.dtype not in (torch.int32, torch.int64):
        raise TypeError("input_ids must contain integer token IDs.")
    if isinstance(draft_steps, bool) or not isinstance(draft_steps, int) or draft_steps <= 0:
        raise ValueError("draft_steps must be a positive integer.")
    if target_model.config.vocab_size != draft_model.config.vocab_size:
        raise ValueError("target and draft models must use the same vocabulary size.")
    if input_ids.shape[1] > target_model.config.max_seq_len or input_ids.shape[1] > draft_model.config.max_seq_len:
        raise ValueError("prompt exceeds a model's context window.")
    if config.eos_token_id is not None and config.eos_token_id >= target_model.config.vocab_size:
        raise ValueError("eos_token_id is outside the model vocabulary.")

    target_was_training, draft_was_training = target_model.training, draft_model.training
    target_model.eval()
    draft_model.eval()
    tokens = input_ids.clone()
    generator = None
    if config.seed is not None:
        generator = torch.Generator(device=input_ids.device).manual_seed(config.seed)

    try:
        with torch.inference_mode():
            remaining = config.max_new_tokens
            while remaining > 0:
                room = min(
                    target_model.config.max_seq_len - tokens.shape[1],
                    draft_model.config.max_seq_len - tokens.shape[1],
                    remaining - 1,
                )
                # If there is no room to propose and verify plus a bonus,
                # fall back to one exact target-model token.
                if room <= 0:
                    p = _distribution(_last_logits(target_model, tokens), config, tokens)
                    token = torch.multinomial(p, 1, generator=generator) if config.temperature else p.argmax(-1, keepdim=True)
                    tokens = torch.cat((tokens, token), dim=1)
                    remaining -= 1
                    if config.eos_token_id is not None and token.item() == config.eos_token_id:
                        break
                    continue

                proposal_count = min(draft_steps, room)
                proposals = []
                q_distributions = []
                draft_prefix = tokens
                for _ in range(proposal_count):
                    q = _distribution(_last_logits(draft_model, draft_prefix), config, draft_prefix)
                    proposed = torch.multinomial(q, 1, generator=generator) if config.temperature else q.argmax(-1, keepdim=True)
                    proposals.append(proposed)
                    q_distributions.append(q)
                    draft_prefix = torch.cat((draft_prefix, proposed), dim=1)
                    if config.eos_token_id is not None and proposed.item() == config.eos_token_id:
                        break

                proposed_ids = torch.cat(proposals, dim=1)
                target_sequence = torch.cat((tokens, proposed_ids), dim=1)
                target_logits = target_model(target_sequence)["logits"]
                accepted = 0
                correction = None
                for index, proposed in enumerate(proposals):
                    history = tokens if index == 0 else torch.cat((tokens, proposed_ids[:, :index]), dim=1)
                    p = _distribution(target_logits[:, tokens.shape[1] - 1 + index, :], config, history)
                    q = q_distributions[index]
                    if config.temperature == 0:
                        chosen = p.argmax(-1, keepdim=True)
                        if torch.equal(proposed, chosen):
                            accepted += 1
                            if config.eos_token_id is not None and proposed.item() == config.eos_token_id:
                                break
                            continue
                        correction = chosen
                        break
                    proposed_probability = p.gather(1, proposed)
                    draft_probability = q.gather(1, proposed).clamp_min(torch.finfo(torch.float32).tiny)
                    acceptance = torch.minimum(torch.ones_like(proposed_probability), proposed_probability / draft_probability)
                    uniform = torch.rand(acceptance.shape, device=acceptance.device, generator=generator)
                    if bool((uniform <= acceptance).item()):
                        accepted += 1
                        if config.eos_token_id is not None and proposed.item() == config.eos_token_id:
                            break
                    else:
                        residual = (p - q).clamp_min(0)
                        if residual.sum() <= 0:
                            residual = p
                        residual = residual / residual.sum(dim=-1, keepdim=True)
                        correction = torch.multinomial(residual, 1, generator=generator)
                        break

                tokens = torch.cat((tokens, proposed_ids[:, :accepted]), dim=1)
                remaining -= accepted
                if config.eos_token_id is not None and accepted and tokens[0, -1].item() == config.eos_token_id:
                    break
                if correction is not None:
                    tokens = torch.cat((tokens, correction), dim=1)
                    remaining -= 1
                    if config.eos_token_id is not None and correction.item() == config.eos_token_id:
                        break
                    continue
                if accepted == len(proposals):
                    if remaining <= 0:
                        break
                    # Bonus token is sampled from target distribution after
                    # the final accepted candidate.
                    bonus_history = tokens
                    bonus_logits = target_model(target_sequence)["logits"][:, -1, :]
                    p_bonus = _distribution(bonus_logits, config, bonus_history)
                    bonus = torch.multinomial(p_bonus, 1, generator=generator) if config.temperature else p_bonus.argmax(-1, keepdim=True)
                    tokens = torch.cat((tokens, bonus), dim=1)
                    remaining -= 1
                    if config.eos_token_id is not None and bonus.item() == config.eos_token_id:
                        break
            return tokens
    finally:
        target_model.train(target_was_training)
        draft_model.train(draft_was_training)
