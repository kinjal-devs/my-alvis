"""Deterministic byte-pair encoding (BPE) training and application."""

from __future__ import annotations

from collections import Counter
from typing import Iterable

from .vocabulary import Vocabulary

Pair = tuple[int, int]


def _merge_pair(sequence: list[int], pair: Pair, merged_id: int) -> list[int]:
    result: list[int] = []
    index = 0
    while index < len(sequence):
        if index + 1 < len(sequence) and (sequence[index], sequence[index + 1]) == pair:
            result.append(merged_id)
            index += 2
        else:
            result.append(sequence[index])
            index += 1
    return result


def apply_bpe(token_ids: Iterable[int], merges: list[Pair]) -> list[int]:
    """Apply learned merges in their training order."""
    result = list(token_ids)
    for pair, merged_id in merges:
        result = _merge_pair(result, pair, merged_id)
    return result


def train_bpe(
    sequences: Iterable[bytes],
    vocabulary: Vocabulary,
    num_merges: int,
    min_frequency: int = 2,
) -> list[Pair]:
    """Learn BPE merges from UTF-8 byte sequences.

    Ties are resolved lexicographically, making training reproducible.
    """
    if num_merges < 0:
        raise ValueError("num_merges cannot be negative.")
    if min_frequency < 1:
        raise ValueError("min_frequency must be at least 1.")

    encoded = [[byte + 4 for byte in sequence] for sequence in sequences]
    merges: list[Pair] = []

    for _ in range(num_merges):
        counts: Counter[Pair] = Counter()
        for sequence in encoded:
            counts.update(zip(sequence, sequence[1:]))
        if not counts:
            break
        best_pair, frequency = min(
            counts.items(), key=lambda item: (-item[1], item[0])
        )
        if frequency < min_frequency:
            break

        merged_bytes = vocabulary.token_bytes(best_pair[0]) + vocabulary.token_bytes(best_pair[1])
        merged_id = vocabulary.add_token(merged_bytes)
        merges.append((best_pair, merged_id))
        encoded = [_merge_pair(sequence, best_pair, merged_id) for sequence in encoded]

    return merges
