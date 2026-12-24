"""Validated, provenance-aware semantic memory records."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any
from uuid import uuid4

SCHEMA_VERSION = 1
VALID_STATUSES = frozenset({"candidate", "active", "superseded", "archived", "expired"})


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _timestamp(value: str, name: str) -> None:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be an ISO-8601 string.")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError(f"{name} must be an ISO-8601 timestamp.") from exc
    if parsed.tzinfo is None:
        raise ValueError(f"{name} must include a timezone.")


def _json_value(value: Any, depth: int = 0) -> None:
    if depth > 10:
        raise ValueError("metadata nesting exceeds the supported depth.")
    if value is None or isinstance(value, (str, bool, int)):
        return
    if isinstance(value, float):
        if value != value or value in (float("inf"), float("-inf")):
            raise ValueError("metadata numbers must be finite.")
        return
    if isinstance(value, list):
        for item in value:
            _json_value(item, depth + 1)
        return
    if isinstance(value, dict):
        if not all(isinstance(k, str) for k in value):
            raise TypeError("metadata keys must be strings.")
        for item in value.values():
            _json_value(item, depth + 1)
        return
    raise TypeError("metadata must contain JSON-compatible values.")


@dataclass(frozen=True)
class MemoryRecord:
    """A semantic memory item; creation alone never makes it retrievable."""
    content: str
    source: str
    id: str = field(default_factory=lambda: str(uuid4()))
    source_id: str | None = None
    evidence: str | None = None
    category: str = "general"
    tags: tuple[str, ...] = ()
    importance: int = 50
    confidence: float = 1.0
    status: str = "candidate"
    sensitive: bool = False
    created_at: str = field(default_factory=utc_now)
    updated_at: str = field(default_factory=utc_now)
    expires_at: str | None = None
    supersedes: tuple[str, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for name in ("content", "source", "id", "category"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-empty string.")
        if len(self.content) > 8000:
            raise ValueError("content exceeds 8000 characters.")
        if self.source_id is not None and not isinstance(self.source_id, str):
            raise TypeError("source_id must be a string or None.")
        if self.evidence is not None and not isinstance(self.evidence, str):
            raise TypeError("evidence must be a string or None.")
        if not isinstance(self.tags, tuple) or not all(isinstance(x, str) and x.strip() for x in self.tags):
            raise TypeError("tags must be a tuple of non-empty strings.")
        if not isinstance(self.supersedes, tuple) or not all(isinstance(x, str) and x for x in self.supersedes):
            raise TypeError("supersedes must be a tuple of non-empty IDs.")
        if isinstance(self.importance, bool) or not isinstance(self.importance, int) or not 0 <= self.importance <= 100:
            raise ValueError("importance must be an integer from 0 to 100.")
        if isinstance(self.confidence, bool) or not isinstance(self.confidence, (int, float)) or not 0 <= self.confidence <= 1:
            raise ValueError("confidence must be between 0 and 1.")
        if self.status not in VALID_STATUSES:
            raise ValueError(f"status must be one of {sorted(VALID_STATUSES)}.")
        if not isinstance(self.sensitive, bool):
            raise TypeError("sensitive must be a boolean.")
        _timestamp(self.created_at, "created_at")
        _timestamp(self.updated_at, "updated_at")
        if self.expires_at is not None:
            _timestamp(self.expires_at, "expires_at")
        if not isinstance(self.metadata, dict):
            raise TypeError("metadata must be a dictionary.")
        _json_value(self.metadata)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["tags"] = list(self.tags)
        data["supersedes"] = list(self.supersedes)
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "MemoryRecord":
        if not isinstance(data, dict):
            raise ValueError("serialized memory record must be an object.")
        allowed = {field.name for field in __import__("dataclasses").fields(cls)}
        if set(data) - allowed:
            raise ValueError("serialized memory record contains unsupported fields.")
        required = {"content", "source", "id", "created_at", "updated_at"}
        if not required.issubset(data):
            raise ValueError("serialized memory record is missing required fields.")
        values = dict(data)
        values["tags"] = tuple(values.get("tags", ()))
        values["supersedes"] = tuple(values.get("supersedes", ()))
        return cls(**values)
