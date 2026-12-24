"""Typed, inspectable models for symbolic reasoning."""
from __future__ import annotations
from dataclasses import dataclass, field
from uuid import uuid4

def _term(value: str, field_name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty string.")

@dataclass(frozen=True)
class Fact:
    """A grounded subject-predicate-object assertion with provenance."""
    subject: str
    predicate: str
    object: str
    id: str = field(default_factory=lambda: str(uuid4()))
    source: str = "asserted"
    evidence: str | None = None
    derived_by: str | None = None
    premise_ids: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _term(self.subject, "subject")
        _term(self.predicate, "predicate")
        _term(self.object, "object")
        _term(self.id, "id")
        _term(self.source, "source")
        if self.evidence is not None and not isinstance(self.evidence, str):
            raise TypeError("evidence must be a string or None.")
        if self.derived_by is not None:
            _term(self.derived_by, "derived_by")
        if not all(isinstance(item, str) and item for item in self.premise_ids):
            raise ValueError("premise_ids must contain non-empty strings.")
        if self.derived_by is None and self.premise_ids:
            raise ValueError("asserted facts cannot have premise_ids.")

    @property
    def triple(self) -> tuple[str, str, str]:
        return (self.subject, self.predicate, self.object)

@dataclass(frozen=True)
class Pattern:
    """A triple pattern; terms beginning with '?' are variables."""
    subject: str
    predicate: str
    object: str

    def __post_init__(self) -> None:
        _term(self.subject, "subject pattern")
        _term(self.predicate, "predicate pattern")
        _term(self.object, "object pattern")

@dataclass(frozen=True)
class Rule:
    """A positive Horn-style rule with one conclusion."""
    name: str
    premises: tuple[Pattern, ...]
    conclusion: Pattern

    def __post_init__(self) -> None:
        _term(self.name, "rule name")
        if not self.premises:
            raise ValueError("a rule must have at least one premise.")
        if not all(isinstance(item, Pattern) for item in self.premises):
            raise TypeError("rule premises must be Pattern objects.")
        if not isinstance(self.conclusion, Pattern):
            raise TypeError("rule conclusion must be a Pattern.")
        available = {term for pattern in self.premises
                     for term in (pattern.subject, pattern.predicate, pattern.object)
                     if term.startswith("?")}
        required = {term for term in (self.conclusion.subject, self.conclusion.predicate,
                                      self.conclusion.object) if term.startswith("?")}
        if not required.issubset(available):
            raise ValueError("every conclusion variable must appear in a premise.")

@dataclass(frozen=True)
class ReasoningResult:
    """Summary of a forward-chaining run."""
    facts: tuple[Fact, ...]
    derived_facts: tuple[Fact, ...]
    rounds: int
    complete: bool
    stop_reason: str

@dataclass(frozen=True)
class ProofNode:
    """A recursively inspectable explanation for one fact."""
    fact: Fact
    rule_name: str | None = None
    premises: tuple["ProofNode", ...] = ()

@dataclass(frozen=True)
class QueryResult:
    """Facts matching a structured triple query."""
    pattern: Pattern
    matches: tuple[Fact, ...]
