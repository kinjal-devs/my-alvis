"""Conservative text normalization that preserves meaningful punctuation."""
from __future__ import annotations
import unicodedata


def normalize_input(text: str, *, unicode_form: str = "NFC") -> str:
    if not isinstance(text, str):
        raise TypeError("text must be a string.")
    if unicode_form not in {"none", "NFC", "NFKC"}:
        raise ValueError("unicode_form must be 'none', 'NFC', or 'NFKC'.")
    value = text.replace("\\r\\n", "\\n").replace("\\r", "\\n")
    value = "".join(ch for ch in value if ch in "\\n\\t" or unicodedata.category(ch) != "Cc")
    if unicode_form != "none":
        value = unicodedata.normalize(unicode_form, value)
    return value.strip()
