"""Dependency-free script-based language identification baseline."""
from __future__ import annotations
from collections import Counter
from .models import Language

_SCRIPT_LANGUAGES = {
    "Devanagari": ("hi", "Hindi"), "Bengali": ("bn", "Bengali"),
    "Gurmukhi": ("pa", "Punjabi"), "Gujarati": ("gu", "Gujarati"),
    "Tamil": ("ta", "Tamil"), "Telugu": ("te", "Telugu"),
    "Kannada": ("kn", "Kannada"), "Malayalam": ("ml", "Malayalam"),
    "Arabic": ("ar", "Arabic"), "Cyrillic": ("ru", "Russian"),
    "Hiragana": ("ja", "Japanese"), "Katakana": ("ja", "Japanese"),
    "CJK": ("zh", "Chinese"), "Hangul": ("ko", "Korean"),
}


def _script(ch: str) -> str | None:
    cp = ord(ch)
    if 0x0900 <= cp <= 0x097F: return "Devanagari"
    if 0x0980 <= cp <= 0x09FF: return "Bengali"
    if 0x0A00 <= cp <= 0x0A7F: return "Gurmukhi"
    if 0x0A80 <= cp <= 0x0AFF: return "Gujarati"
    if 0x0B80 <= cp <= 0x0BFF: return "Tamil"
    if 0x0C00 <= cp <= 0x0C7F: return "Telugu"
    if 0x0C80 <= cp <= 0x0CFF: return "Kannada"
    if 0x0D00 <= cp <= 0x0D7F: return "Malayalam"
    if 0x0600 <= cp <= 0x06FF: return "Arabic"
    if 0x0400 <= cp <= 0x052F: return "Cyrillic"
    if 0x3040 <= cp <= 0x309F: return "Hiragana"
    if 0x30A0 <= cp <= 0x30FF: return "Katakana"
    if 0x4E00 <= cp <= 0x9FFF: return "CJK"
    if 0xAC00 <= cp <= 0xD7AF: return "Hangul"
    if ch.isascii() and ch.isalpha(): return "Latin"
    return None


def detect_language(text: str) -> Language:
    if not isinstance(text, str):
        raise TypeError("text must be a string.")
    counts = Counter(script for ch in text if (script := _script(ch)))
    total = sum(counts.values())
    if not total:
        return Language("und", "Undetermined", 0.0)
    script, count = counts.most_common(1)[0]
    if script == "Latin":
        # Script alone cannot reliably distinguish English from other Latin-script languages.
        return Language("und", "Latin-script language", round(count / total, 3), "script-only-heuristic")
    code, name = _SCRIPT_LANGUAGES[script]
    return Language(code, name, round(count / total, 3))
