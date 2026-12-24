"""Transparent intent classification rules; replaceable by a trained classifier."""
from __future__ import annotations
import re
from .models import Intent

_QUESTION = re.compile(r"^(who|what|when|where|why|how|which|whose|whom|can|could|would|will|is|are|am|do|does|did|have|has)\\b", re.I)
_COMMAND = re.compile(r"^(open|close|create|make|build|write|read|show|find|search|explain|summarize|translate|calculate|compare| list|run|start|stop|delete|update|change|set|help)\\b", re.I)
_REQUEST = re.compile(r"\\b(please|could you|can you|would you|i need you to|i want you to)\\b", re.I)
_GREETING = re.compile(r"^(hi|hello|hey|good morning|good afternoon|good evening)\\b", re.I)


def classify_intent(text: str) -> Intent:
    if not isinstance(text, str):
        raise TypeError("text must be a string.")
    value = text.strip()
    if not value:
        return Intent("empty", 1.0)
    if _GREETING.search(value): return Intent("greeting", 0.96)
    if _REQUEST.search(value): return Intent("request", 0.91)
    if _QUESTION.search(value) or value.endswith("?"): return Intent("question", 0.88)
    if _COMMAND.search(value): return Intent("command", 0.84)
    if len(value.split()) <= 3 and value.endswith("!"): return Intent("exclamation", 0.68)
    return Intent("statement", 0.62)
