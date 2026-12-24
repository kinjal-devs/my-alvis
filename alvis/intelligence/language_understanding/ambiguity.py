"""Signals for underspecified references; never silently resolves uncertainty."""
from __future__ import annotations
import re

_RULES = (
    (re.compile(r"\\b(it|this|that|these|those|they|them|he|she|him|her)\\b", re.I), "pronoun_reference", "A pronoun may refer to something outside the available text."),
    (re.compile(r"\\b(the other one|the previous one|same as before|like last time)\\b", re.I), "missing_prior_context", "The request may depend on earlier context."),
    (re.compile(r"\\b(something|someone|somewhere|somehow|a few|some)\\b", re.I), "underspecified_reference", "A referenced item or quantity is not specific."),
    (re.compile(r"\\b(better|best|good|fast|cheap|nearby|soon)\\b", re.I), "unstated_criteria", "A comparative term may need criteria or context."),
)


def detect_ambiguities(text: str) -> tuple[str, ...]:
    if not isinstance(text, str):
        raise TypeError("text must be a string.")
    messages = []
    for pattern, _code, message in _RULES:
        if pattern.search(text):
            messages.append(message)
    return tuple(messages)
