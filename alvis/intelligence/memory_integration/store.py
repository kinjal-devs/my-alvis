"""Bounded semantic memory operations with explicit approval and lifecycle controls."""
from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Iterable

from .models import MemoryRecord, utc_now

MAX_RECORDS = 10_000


def _parse_time(value: str) -> datetime:
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def _tokens(value: str) -> set[str]:
    return {token for token in re.findall(r"[^\W_]+", value.casefold()) if len(token) > 1}


def _key(value: str) -> str:
    return " ".join(value.casefold().split())


@dataclass(frozen=True)
class MemoryWriteResult:
    outcome: str
    record: MemoryRecord | None
    duplicate_id: str | None = None
    conflicting_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class MemoryMatch:
    record: MemoryRecord
    score: float
    matched_terms: tuple[str, ...]


class MemoryStore:
    """In-memory semantic store; persistence is provided by persistence.py.

    Writes require explicit user approval. Sensitive records additionally require
    allow_sensitive=True. No conversation transcript is ingested automatically.
    """
    def __init__(self, records: Iterable[MemoryRecord] = ()) -> None:
        self._records: dict[str, MemoryRecord] = {}
        for record in records:
            if not isinstance(record, MemoryRecord):
                raise TypeError("records must contain MemoryRecord instances.")
            if record.id in self._records:
                raise ValueError(f"duplicate memory id: {record.id}")
            self._records[record.id] = record
        if len(self._records) > MAX_RECORDS:
            raise ValueError("memory store exceeds the maximum record count.")

    @property
    def records(self) -> tuple[MemoryRecord, ...]:
        return tuple(self._records.values())

    def get(self, memory_id: str) -> MemoryRecord | None:
        return self._records.get(memory_id)

    def add(self, record: MemoryRecord, *, user_approved: bool = False,
            allow_sensitive: bool = False) -> MemoryWriteResult:
        if not isinstance(record, MemoryRecord):
            raise TypeError("record must be a MemoryRecord.")
        if not user_approved:
            raise PermissionError("explicit user approval is required to store memory.")
        if record.sensitive and not allow_sensitive:
            raise PermissionError("sensitive memory requires separate explicit approval.")
        if record.id in self._records:
            raise ValueError(f"duplicate memory id: {record.id}")
        if len(self._records) >= MAX_RECORDS:
            raise ValueError("memory store is full.")
        key = _key(record.content)
        duplicate = next((item for item in self._records.values()
                          if item.status not in {"superseded", "archived", "expired"}
                          and _key(item.content) == key), None)
        if duplicate:
            return MemoryWriteResult("duplicate", duplicate, duplicate_id=duplicate.id)
        conflicts = tuple(item.id for item in self._records.values()
                          if item.status in {"candidate", "active"}
                          and item.category == record.category
                          and _key(item.content) != key
                          and _tokens(item.content) & _tokens(record.content)
                          and len(_tokens(item.content) & _tokens(record.content)) >= 2)
        self._records[record.id] = record
        return MemoryWriteResult("conflict" if conflicts else "stored", record,
                                 conflicting_ids=conflicts)

    def activate(self, memory_id: str, *, supersede: Iterable[str] = ()) -> MemoryRecord:
        record = self._require(memory_id)
        if record.status not in {"candidate", "active"}:
            raise ValueError("only candidate or active records can be activated.")
        targets = tuple(supersede)
        for target_id in targets:
            if target_id == memory_id:
                raise ValueError("a record cannot supersede itself.")
            target = self._require(target_id)
            if target.status not in {"active", "candidate"}:
                raise ValueError(f"cannot supersede record in state {target.status!r}.")
        now = utc_now()
        for target_id in targets:
            old = self._records[target_id]
            self._records[target_id] = _replace(old, status="superseded", updated_at=now)
        updated = _replace(record, status="active", updated_at=now,
                           supersedes=tuple(dict.fromkeys((*record.supersedes, *targets))))
        self._records[memory_id] = updated
        return updated

    def archive(self, memory_id: str) -> MemoryRecord:
        record = self._require(memory_id)
        if record.status in {"superseded", "expired"}:
            raise ValueError(f"cannot archive record in state {record.status!r}.")
        updated = _replace(record, status="archived", updated_at=utc_now())
        self._records[memory_id] = updated
        return updated

    def delete(self, memory_id: str) -> bool:
        """Permanently remove a record from this store."""
        return self._records.pop(memory_id, None) is not None

    def expire(self, *, now: str | None = None) -> tuple[str, ...]:
        moment = _parse_time(now or utc_now())
        expired: list[str] = []
        for memory_id, record in tuple(self._records.items()):
            if record.status in {"candidate", "active"} and record.expires_at is not None:
                if _parse_time(record.expires_at) <= moment:
                    self._records[memory_id] = _replace(record, status="expired", updated_at=moment.isoformat())
                    expired.append(memory_id)
        return tuple(expired)

    def retrieve(self, query: str, *, limit: int = 10, now: str | None = None,
                 include_sensitive: bool = False) -> tuple[MemoryMatch, ...]:
        if not isinstance(query, str):
            raise TypeError("query must be a string.")
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 0:
            raise ValueError("limit must be a non-negative integer.")
        self.expire(now=now)
        query_terms = _tokens(query)
        if not query_terms or limit == 0:
            return ()
        moment = _parse_time(now or utc_now())
        matches: list[MemoryMatch] = []
        for record in self._records.values():
            if record.status != "active" or (record.sensitive and not include_sensitive):
                continue
            terms = _tokens(record.content) | _tokens(" ".join(record.tags)) | _tokens(record.category)
            overlap = query_terms & terms
            if not overlap:
                continue
            recency_days = max(0.0, (moment - _parse_time(record.updated_at)).total_seconds() / 86400)
            recency = 1.0 / (1.0 + recency_days / 30.0)
            lexical = len(overlap) / max(1, len(query_terms))
            score = 0.65 * lexical + 0.20 * (record.importance / 100) + 0.10 * record.confidence + 0.05 * recency
            matches.append(MemoryMatch(record, round(score, 6), tuple(sorted(overlap))))
        matches.sort(key=lambda item: (item.score, item.record.updated_at, item.record.id), reverse=True)
        return tuple(matches[:limit])

    def _require(self, memory_id: str) -> MemoryRecord:
        try:
            return self._records[memory_id]
        except KeyError as exc:
            raise KeyError(f"unknown memory id: {memory_id}") from exc


def _replace(record: MemoryRecord, **changes: object) -> MemoryRecord:
    from dataclasses import replace
    return replace(record, **changes)


def memory_from_fact(fact: object, *, category: str = "fact") -> MemoryRecord:
    """Adapt a reasoning Fact without discarding its provenance."""
    required = ("subject", "predicate", "object", "id", "source", "evidence")
    if not all(hasattr(fact, name) for name in required):
        raise TypeError("fact must provide subject, predicate, object, id, source, and evidence.")
    content = f"{fact.subject} {fact.predicate} {fact.object}"
    return MemoryRecord(content=content, source=f"reasoning:{fact.source}",
                        source_id=str(fact.id), evidence=fact.evidence, category=category,
                        metadata={"kind": "reasoning_fact"})
