"""Lossless text preprocessing before byte-level tokenization.

The default pipeline validates Unicode and applies the tokenizer's configured
normalization. It deliberately preserves whitespace, punctuation, casing, and
control characters: silent cleanup would make encode/decode lossy.
"""
from __future__ import annotations

from collections.abc import Iterable

from .normalization import normalize_text


def preprocess_text(text: str, normalization: str = "none") -> str:
    """Validate and normalize one input string without lossy cleanup."""
    if not isinstance(text, str):
        raise TypeError("Tokenizer input must be a string.")
    # Python strings can contain lone UTF-16 surrogate code points. They are
    # not valid Unicode scalar values and cannot be encoded as strict UTF-8.
    if any(0xD800 <= ord(character) <= 0xDFFF for character in text):
        raise ValueError("Tokenizer input contains an unpaired Unicode surrogate.")
    return normalize_text(text, normalization)


def preprocess_corpus(texts: Iterable[str], normalization: str = "none") -> list[str]:
    """Validate and normalize a corpus using the exact runtime policy."""
    return [preprocess_text(text, normalization) for text in texts]
