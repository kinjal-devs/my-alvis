"""Token-budget helpers for context selection."""
from __future__ import annotations
from math import ceil
from typing import Protocol
from .models import ContextMessage

class TokenCounter(Protocol):
    """Callable that returns the token count for a text string."""
    def __call__(self, text: str) -> int: ...

def estimate_utf8_tokens(text: str) -> int:
    """Conservative rough estimate; not a substitute for the model tokenizer."""
    if not isinstance(text, str):
        raise TypeError("text must be a string.")
    if not text:
        return 0
    return max(1, ceil(len(text.encode("utf-8")) / 4))

def tokenizer_counter(tokenizer: object) -> TokenCounter:
    """Adapt the project's tokenizer to the context manager's counter contract."""
    encode = getattr(tokenizer, "encode", None)
    if not callable(encode):
        raise TypeError("tokenizer must expose a callable encode(text) method.")
    def count(text: str) -> int:
        result = encode(text)
        if not hasattr(result, "__len__"):
            raise TypeError("tokenizer.encode() must return a sized sequence.")
        return len(result)
    return count

def message_token_cost(message: ContextMessage, counter: TokenCounter) -> int:
    """Count content plus a small fixed role/metadata framing allowance."""
    count = counter(message.content)
    if isinstance(count, bool) or not isinstance(count, int) or count < 0:
        raise ValueError("token counter must return a non-negative integer.")
    return count + 4
