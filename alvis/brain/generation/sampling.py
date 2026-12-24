"""Numerically stable next-token filtering and selection."""
from __future__ import annotations
import torch

def apply_repetition_penalty(logits: torch.Tensor, input_ids: torch.Tensor, penalty: float) -> torch.Tensor:
    """Apply the sign-aware repetition penalty to tokens already in each row."""
    if penalty == 1.0:
        return logits
    adjusted = logits.clone()
    for row in range(input_ids.shape[0]):
        token_ids = torch.unique(input_ids[row])
        values = adjusted[row, token_ids]
        adjusted[row, token_ids] = torch.where(values < 0, values * penalty, values / penalty)
    return adjusted

def filter_logits(logits: torch.Tensor, top_k: int | None = None, top_p: float = 1.0) -> torch.Tensor:
    """Mask tokens outside top-k and/or nucleus probability mass."""
    if logits.ndim != 2:
        raise ValueError("logits must have shape (batch, vocabulary).")
    filtered = logits.clone()
    if top_k is not None and top_k < filtered.shape[-1]:
        threshold = torch.topk(filtered, top_k, dim=-1).values[:, -1, None]
        filtered.masked_fill_(filtered < threshold, -torch.inf)
    if top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(filtered, descending=True, dim=-1)
        sorted_probs = torch.softmax(sorted_logits.float(), dim=-1)
        cumulative_probs = sorted_probs.cumsum(dim=-1)
        remove = cumulative_probs - sorted_probs >= top_p
        sorted_logits = sorted_logits.masked_fill(remove, -torch.inf)
        filtered = torch.full_like(filtered, -torch.inf).scatter( dim=-1, index=sorted_indices, src=sorted_logits)
    return filtered

def select_next_token(logits: torch.Tensor, *, temperature: float = 0.0, top_k: int | None = None, top_p: float = 1.0, generator: torch.Generator | None = None) -> torch.Tensor:
    """Select one token per batch row; temperature zero means greedy."""
    if logits.ndim != 2:
        raise ValueError("logits must have shape (batch, vocabulary).")
    if not torch.isfinite(logits).any(dim=-1).all():
        raise ValueError("Each row must contain at least one finite logit.")
    if temperature == 0.0:
        return logits.argmax(dim=-1, keepdim=True)
    filtered = filter_logits(logits / temperature, top_k=top_k, top_p=top_p)
    probabilities = torch.softmax(filtered.float(), dim=-1)
    if not torch.isfinite(probabilities).all():
        raise ValueError("Sampling produced invalid probabilities.")
    return torch.multinomial(probabilities, num_samples=1, generator=generator)
