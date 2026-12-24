"""Conservative entity extraction with source spans and normalized values."""
from __future__ import annotations
import re
from .models import Entity

_PATTERNS = (
    ("EMAIL", re.compile(r"(?<![\\w.+-])[\\w.+-]+@[\\w-]+(?:\\.[\\w-]+)+(?![\\w.-])")),
    ("URL", re.compile(r"\\bhttps?://[^\\s<>]+", re.I)),
    ("DATE", re.compile(r"\\b(?:\\d{4}-\\d{1,2}-\\d{1,2}|\\d{1,2}[/-]\\d{1,2}[/-]\\d{2,4})\\b")),
    ("TIME", re.compile(r"\\b(?:[01]?\\d|2[0-3]):[0-5]\\d(?:\\s?[ap]m)?\\b", re.I)),
    ("NUMBER", re.compile(r"(?<![\\w])[-+]?\\d+(?:[.,]\\d+)?%?(?![\\w])")),
    ("QUOTED_TEXT", re.compile(r'(["“])(.+?)["”]|\u0027(.+?)\u0027')),
)


def extract_entities(text: str) -> tuple[Entity, ...]:
    if not isinstance(text, str):
        raise TypeError("text must be a string.")
    found: list[Entity] = []
    occupied: list[tuple[int, int]] = []
    for label, pattern in _PATTERNS:
        for match in pattern.finditer(text):
            start, end = match.span()
            if any(start < right and end > left for left, right in occupied):
                continue
            value = match.group(0).strip(".,;:!?")
            if not value:
                continue
            end = start + len(value)
            normalized = value.casefold() if label in {"EMAIL", "URL"} else value
            found.append(Entity(value, label, start, end, normalized))
            occupied.append((start, end))
    found.sort(key=lambda item: (item.start, item.end))
    return tuple(found)
