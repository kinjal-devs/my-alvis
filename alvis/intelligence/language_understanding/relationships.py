"""Lightweight, evidence-preserving relationship extraction baseline."""
from __future__ import annotations
import re
from .models import Relationship

_PATTERNS = (
    re.compile(r"\\b([A-Z][\\w'-]*)\\s+(likes|loves|owns|uses|built|created|wrote|designed|works at|lives in)\\s+([A-Z][\\w'-]*(?:\\s+[A-Z][\\w'-]*)?)", re.I),
    re.compile(r"\\b([A-Z][\\w'-]*)\\s+(is|was|are|were)\\s+(?:a|an|the)?\\s*([\\w-]+)", re.I),
)


def extract_relationships(text: str) -> tuple[Relationship, ...]:
    if not isinstance(text, str):
        raise TypeError("text must be a string.")
    results = []
    for pattern in _PATTERNS:
        for match in pattern.finditer(text):
            subject, predicate, obj = (part.strip() for part in match.groups())
            results.append(Relationship(subject, predicate.casefold(), obj, match.group(0), *match.span()))
    results.sort(key=lambda item: (item.start, item.end))
    return tuple(results)
