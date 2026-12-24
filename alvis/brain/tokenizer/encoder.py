"""Text-to-token-ID encoding helpers."""

from .bpe import Pair, apply_bpe


def encode_bytes(data: bytes, merges: list[Pair]) -> list[int]:
    """Encode arbitrary bytes; every possible byte has a base vocabulary ID."""
    return apply_bpe((value + 4 for value in data), merges)
