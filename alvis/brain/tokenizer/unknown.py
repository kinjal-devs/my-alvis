"""Explicit out-of-vocabulary policy for byte-level tokenization.

Normal text encoding never needs UNK: all 256 byte values are reserved in the
base vocabulary. This module handles vocabulary lookups from callers that
already have a token piece which is not present in a particular vocabulary.
"""
from __future__ import annotations

from typing import Literal

from .special_tokens import UNK_ID
from .vocabulary import Vocabulary

UnknownPolicy = Literal["error", "unk"]


def resolve_token_id(
    token: bytes,
    vocabulary: Vocabulary,
    unknown_policy: UnknownPolicy = "error",
) -> int:
    """Resolve a byte token ID, raising or returning UNK_ID for OOV pieces."""
    if not isinstance(vocabulary, Vocabulary):
        raise TypeError("vocabulary must be a Vocabulary instance.")
    if unknown_policy not in ("error", "unk"):
        raise ValueError("unknown_policy must be 'error' or 'unk'.")
    try:
        return vocabulary.token_id(token)
    except KeyError:
        if unknown_policy == "unk":
            return UNK_ID
        raise
