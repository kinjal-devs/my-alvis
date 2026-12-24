"""Typed result models for language understanding."""
from __future__ import annotations
from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class Span:
    text: str
    start: int
    end: int

    def __post_init__(self) -> None:
        if self.start < 0 or self.end < self.start:
            raise ValueError("Span offsets must satisfy 0 <= start <= end.")


@dataclass(frozen=True)
class Language:
    code: str
    name: str
    confidence: float
    method: str = "unicode-script-heuristic"


@dataclass(frozen=True)
class Intent:
    label: str
    confidence: float
    method: str = "rule-based-baseline"


@dataclass(frozen=True)
class Entity:
    text: str
    label: str
    start: int
    end: int
    normalized_value: str | None = None


@dataclass(frozen=True)
class Relationship:
    subject: str
    predicate: str
    object: str
    evidence: str
    start: int
    end: int


@dataclass(frozen=True)
class AnalysisResult:
    original_text: str
    normalized_text: str
    language: Language
    intent: Intent
    entities: tuple[Entity, ...] = ()
    relationships: tuple[Relationship, ...] = ()
    ambiguities: tuple[str, ...] = ()
    confidence: float = 0.0
    structured: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable representation of this analysis."""
        return asdict(self)
