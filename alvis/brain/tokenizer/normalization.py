"""Explicit, opt-in Unicode normalization for tokenizer input."""

import unicodedata


def normalize_text(text: str, mode: str = "none") -> str:
    if not isinstance(text, str):
        raise TypeError("Tokenizer input must be a string.")
    if mode == "none":
        return text
    if mode in ("NFC", "NFKC"):
        return unicodedata.normalize(mode, text)
    raise ValueError("Normalization mode must be 'none', 'NFC', or 'NFKC'.")
