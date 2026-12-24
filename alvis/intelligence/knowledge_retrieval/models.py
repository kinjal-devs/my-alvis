"""Validated source documents, chunks, and traceable retrieval results."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any
from uuid import uuid4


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
        if not all(isinstance(key, str) for key in value):
            raise TypeError("metadata keys must be strings.")
        for item in value.values():
            _json_value(item, depth + 1)
        return
    raise TypeError("metadata must contain JSON-compatible values.")


@dataclass(frozen=True)
class KnowledgeDocument:
    """A caller-supplied document; source_uri is descriptive, never fetched."""
    title: str
    content: str
    source: str
    id: str = field(default_factory=lambda: str(uuid4()))
    source_uri: str | None = None
    tags: tuple[str, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for name in ("title", "content", "source", "id"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-empty string.")
        if len(self.content) > 1_000_000:
            raise ValueError("document content exceeds 1,000,000 characters.")
        if self.source_uri is not None and not isinstance(self.source_uri, str):
            raise TypeError("source_uri must be a string or None.")
        if not isinstance(self.tags, tuple) or not all(isinstance(tag, str) and tag.strip() for tag in self.tags):
            raise TypeError("tags must be a tuple of non-empty strings.")
        if not isinstance(self.metadata, dict):
            raise TypeError("metadata must be a dictionary.")
        _json_value(self.metadata)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["tags"] = list(self.tags)
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "KnowledgeDocument":
        if not isinstance(data, dict):
            raise ValueError("serialized document must be an object.")
        allowed = {"title", "content", "source", "id", "source_uri", "tags", "metadata"}
        if set(data) - allowed or not {"title", "content", "source", "id"}.issubset(data):
            raise ValueError("serialized document has unsupported or missing fields.")
        values = dict(data)
        values["tags"] = tuple(values.get("tags", ()))
        return cls(**values)


@dataclass(frozen=True)
class KnowledgeChunk:
    """A passage with offsets into its original document."""
    id: str
    document_id: str
    title: str
    source: str
    source_uri: str | None
    text: str
    start: int
    end: int
    tags: tuple[str, ...] = ()


@dataclass(frozen=True)
class RetrievalResult:
    """One ranked passage with enough provenance to cite its source."""
    chunk: KnowledgeChunk
    score: float
    matched_terms: tuple[str, ...]

    @property
    def citation(self) -> dict[str, Any]:
        return {
            "document_id": self.chunk.document_id,
            "chunk_id": self.chunk.id,
            "title": self.chunk.title,
            "source": self.chunk.source,
            "source_uri": self.chunk.source_uri,
            "start": self.chunk.start,
            "end": self.chunk.end,
            "excerpt": self.chunk.text,
        }


@dataclass(frozen=True)
class IngestionResult:
    outcome: str
    document_id: str | None
    chunk_count: int
    duplicate_document_id: str | None = None
