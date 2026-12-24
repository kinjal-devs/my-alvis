"""Deterministic byte-pair encoding (BPE) training and application."""
from __future__ import annotations
from collections import Counter
from collections.abc import Iterable
from .special_tokens import NUM_SPECIAL_TOKENS
from .vocabulary import Vocabulary
Pair = tuple[int, int]

def _merge_pair(sequence: list[int], pair: Pair, merged_id: int) -> list[int]:
    """Replace non-overlapping occurrences of pair from left to right."""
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

def apply_bpe(token_ids: Iterable[int], merges: list[tuple[Pair, int]]) -> list[int]:
    """Apply learned merges in exactly the order in which they were trained."""
    result = list(token_ids)
    for pair, merged_id in merges:
        result = _merge_pair(result, pair, merged_id)
    return result

def train_bpe(sequences: Iterable[bytes], vocabulary: Vocabulary, num_merges: int, min_frequency: int = 2) -> list[tuple[Pair, int]]:
    """Learn deterministic BPE merges from byte sequences.

    Pair frequency is counted across the corpus. Most-frequent pairs win;
    lexicographic pair order breaks ties, making training reproducible.
    """
    if isinstance(num_merges, bool) or not isinstance(num_merges, int):
        raise TypeError("num_merges must be an integer.")
    if num_merges < 0:
        raise ValueError("num_merges cannot be negative.")
    if isinstance(min_frequency, bool) or not isinstance(min_frequency, int):
        raise TypeError("min_frequency must be an integer.")
    if min_frequency < 1:
        raise ValueError("min_frequency must be at least 1.")
    if not isinstance(vocabulary, Vocabulary):
        raise TypeError("vocabulary must be a Vocabulary instance.")
    encoded: list[list[int]] = []
    for sequence in sequences:
        if not isinstance(sequence, bytes):
            raise TypeError("BPE training sequences must be bytes.")
        encoded.append([value + NUM_SPECIAL_TOKENS for value in sequence])
    merges: list[tuple[Pair, int]] = []
    for _ in range(num_merges):
        counts: Counter[Pair] = Counter()
        for sequence in encoded:
            counts.update(zip(sequence, sequence[1:]))
        if not counts:
            break
        best_pair, frequency = min(counts.items(), key=lambda item: (-item[1], item[0]))
        if frequency < min_frequency:
            break
        merged_bytes = vocabulary.token_bytes(best_pair[0]) + vocabulary.token_bytes(best_pair[1])
        merged_id = vocabulary.add_token(merged_bytes)
        merges.append((best_pair, merged_id))
        encoded = [_merge_pair(sequence, best_pair, merged_id) for sequence in encoded]
    return merges
