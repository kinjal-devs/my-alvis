"""Token-level flattening and truncation for selected conversation context."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .models import ContextWindow


@dataclass(frozen=True)
class MessageTokenSpan:
    """Half-open token range for one message in a flattened model sequence."""
    message_id: str
    role: str
    start: int
    end: int
    source_start: int

    def __post_init__(self) -> None:
        if not self.message_id or not self.role:
            raise ValueError("message_id and role must be non-empty.")
        if any(isinstance(v, bool) or not isinstance(v, int) or v < 0
               for v in (self.start, self.end, self.source_start)):
            raise ValueError("token span positions must be non-negative integers.")
        if self.end < self.start:
            raise ValueError("span end cannot precede span start.")


@dataclass(frozen=True)
class TokenSequence:
    """A flattened token sequence with model positions and source offsets."""
    token_ids: tuple[int, ...]
    position_ids: tuple[int, ...]
    source_position_ids: tuple[int, ...]
    message_spans: tuple[MessageTokenSpan, ...]
    truncated_tokens: int = 0

    def __post_init__(self) -> None:
        size = len(self.token_ids)
        if len(self.position_ids) != size or len(self.source_position_ids) != size:
            raise ValueError("token and position arrays must have equal lengths.")
        if self.position_ids != tuple(range(size)):
            raise ValueError("position_ids must be contiguous and start at zero.")
        if any(isinstance(token, bool) or not isinstance(token, int) or token < 0
               for token in self.token_ids):
            raise ValueError("token_ids must be non-negative integers.")
        if any(isinstance(pos, bool) or not isinstance(pos, int) or pos < 0
               for pos in self.source_position_ids):
            raise ValueError("source positions must be non-negative integers.")
        if isinstance(self.truncated_tokens, bool) or not isinstance(self.truncated_tokens, int) or self.truncated_tokens < 0:
            raise ValueError("truncated_tokens must be a non-negative integer.")
        previous_end = 0
        for span in self.message_spans:
            if span.end > size or span.start < previous_end:
                raise ValueError("message spans must be ordered and inside the token sequence.")
            previous_end = span.end

    @property
    def attention_mask(self) -> tuple[bool, ...]:
        """All emitted tokens are real tokens; batching adds padding separately."""
        return (True,) * len(self.token_ids)


def encode_context_window(
    window: ContextWindow,
    tokenizer: Any,
    *,
    max_tokens: int | None = None,
) -> TokenSequence:
    """Encode messages and keep the newest token tail when max_tokens is set.

    Truncation is token-level and explicit. Source positions refer to the
    untruncated flattened stream; model position_ids are reset to 0..N-1.
    The caller remains responsible for applying its chat template and special
    tokens consistently with model training.
    """
    if not isinstance(window, ContextWindow):
        raise TypeError("window must be a ContextWindow.")
    encode = getattr(tokenizer, "encode", None)
    if not callable(encode):
        raise TypeError("tokenizer must expose encode(text).")
    if max_tokens is not None and (
        isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens < 0
    ):
        raise ValueError("max_tokens must be a non-negative integer or None.")

    tokens: list[int] = []
    raw_spans: list[tuple[str, str, int, int]] = []
    for message in window.messages:
        encoded = encode(message.content)
        if hasattr(encoded, "tolist"):
            encoded = encoded.tolist()
        if not isinstance(encoded, (list, tuple)):
            raise TypeError("tokenizer.encode() must return a list or tuple of token IDs.")
        start = len(tokens)
        for token in encoded:
            if isinstance(token, bool) or not isinstance(token, int) or token < 0:
                raise ValueError("tokenizer returned an invalid token ID.")
            tokens.append(token)
        raw_spans.append((message.id, message.role, start, len(tokens)))

    original_length = len(tokens)
    drop = max(0, original_length - max_tokens) if max_tokens is not None else 0
    kept = tokens[drop:]
    spans: list[MessageTokenSpan] = []
    for message_id, role, start, end in raw_spans:
        clipped_start = max(start, drop)
        clipped_end = max(end, drop)
        if clipped_start < clipped_end:
            spans.append(MessageTokenSpan(
                message_id=message_id,
                role=role,
                start=clipped_start - drop,
                end=clipped_end - drop,
                source_start=clipped_start,
            ))
    return TokenSequence(
        token_ids=tuple(kept),
        position_ids=tuple(range(len(kept))),
        source_position_ids=tuple(range(drop, original_length)),
        message_spans=tuple(spans),
        truncated_tokens=drop,
    )
