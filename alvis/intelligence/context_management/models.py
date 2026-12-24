"""Validated data models for transient conversation context."""
from __future__ import annotations
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any
from uuid import uuid4

SCHEMA_VERSION = 1
VALID_ROLES = frozenset({"system", "developer", "user", "assistant", "tool"})

def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()

def _validate_json_value(value: Any, *, depth: int = 0) -> None:
    if depth > 12:
        raise ValueError("metadata nesting exceeds the supported depth.")
    if value is None or isinstance(value, (str, bool, int)):
        return
    if isinstance(value, float):
        if value != value or value in (float("inf"), float("-inf")):
            raise ValueError("metadata numbers must be finite.")
        return
    if isinstance(value, list):
        for item in value:
            _validate_json_value(item, depth=depth + 1)
        return
    if isinstance(value, dict):
        if not all(isinstance(key, str) for key in value):
            raise TypeError("metadata object keys must be strings.")
        for item in value.values():
            _validate_json_value(item, depth=depth + 1)
        return
    raise TypeError("metadata must contain JSON-compatible values only.")

@dataclass(frozen=True)
class ContextMessage:
    """One immutable conversation item; metadata must be JSON-compatible."""
    role: str
    content: str
    id: str = field(default_factory=lambda: str(uuid4()))
    created_at: str = field(default_factory=utc_now)
    metadata: dict[str, Any] = field(default_factory=dict)
    priority: int = 50
    pinned: bool = False
    turn_index: int | None = None

    def __post_init__(self) -> None:
        if self.role not in VALID_ROLES:
            raise ValueError(f"role must be one of {sorted(VALID_ROLES)}.")
        if not isinstance(self.content, str):
            raise TypeError("content must be a string.")
        if not self.id or not isinstance(self.id, str):
            raise ValueError("id must be a non-empty string.")
        try:
            parsed = datetime.fromisoformat(self.created_at.replace("Z", "+00:00"))
        except (TypeError, ValueError) as exc:
            raise ValueError("created_at must be an ISO-8601 timestamp.") from exc
        if parsed.tzinfo is None:
            raise ValueError("created_at must include a timezone.")
        if not isinstance(self.priority, int) or isinstance(self.priority, bool) or not 0 <= self.priority <= 100:
            raise ValueError("priority must be an integer from 0 to 100.")
        if not isinstance(self.pinned, bool):
            raise TypeError("pinned must be a boolean.")
        if self.turn_index is not None and (
            not isinstance(self.turn_index, int) or isinstance(self.turn_index, bool) or self.turn_index < 0
        ):
            raise ValueError("turn_index must be a non-negative integer or None.")
        if not isinstance(self.metadata, dict):
            raise TypeError("metadata must be a dictionary.")
        _validate_json_value(self.metadata)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

@dataclass(frozen=True)
class ConversationContext:
    """Serializable snapshot of one conversation's transient working context."""
    conversation_id: str
    messages: tuple[ContextMessage, ...] = ()
    schema_version: int = SCHEMA_VERSION
    created_at: str = field(default_factory=utc_now)
    updated_at: str = field(default_factory=utc_now)

    def __post_init__(self) -> None:
        if not self.conversation_id:
            raise ValueError("conversation_id must be non-empty.")
        if self.schema_version != SCHEMA_VERSION:
            raise ValueError(f"Unsupported context schema version: {self.schema_version}.")
        if not all(isinstance(message, ContextMessage) for message in self.messages):
            raise TypeError("messages must contain ContextMessage objects.")
        ids = [message.id for message in self.messages]
        if len(ids) != len(set(ids)):
            raise ValueError("message IDs must be unique.")

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "conversation_id": self.conversation_id,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "messages": [message.to_dict() for message in self.messages],
        }

@dataclass(frozen=True)
class ContextWindow:
    """Selected messages plus transparent accounting for a model input window."""
    messages: tuple[ContextMessage, ...]
    omitted_message_ids: tuple[str, ...]
    estimated_tokens: int
    token_budget: int
    overflow: bool = False

    @property
    def contents(self) -> tuple[str, ...]:
        return tuple(message.content for message in self.messages)
