"""Licensed-corpus ingestion, filtering, deduplication, and deterministic mixing."""
from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import random
import re
import unicodedata
from collections.abc import Iterable, Mapping


@dataclass(frozen=True)
class CorpusDocument:
    text: str
    source: str
    metadata: dict = field(default_factory=dict)


@dataclass
class CorpusReport:
    read: int = 0
    kept: int = 0
    rejected_empty: int = 0
    rejected_too_short: int = 0
    rejected_too_long: int = 0
    duplicates: int = 0


def load_jsonl_corpus(paths: Iterable[str | Path]) -> list[CorpusDocument]:
    """Load UTF-8 JSONL files with required string 'text' and optional metadata."""
    documents = []
    for raw_path in paths:
        path = Path(raw_path)
        with path.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid JSON in {path}:{line_number}: {exc.msg}") from exc
                if not isinstance(row, dict) or not isinstance(row.get("text"), str):
                    raise ValueError(f"{path}:{line_number} must be an object with string field 'text'.")
                source = row.get("source", str(path))
                metadata = row.get("metadata", {})
                if not isinstance(source, str) or not isinstance(metadata, dict):
                    raise ValueError(f"{path}:{line_number} has invalid source or metadata.")
                documents.append(CorpusDocument(row["text"], source, metadata))
    return documents


def filter_and_deduplicate(
    documents: Iterable[CorpusDocument],
    min_chars: int = 20,
    max_chars: int | None = 1_000_000,
    normalization: str = "NFC",
) -> tuple[list[CorpusDocument], CorpusReport]:
    """Normalize whitespace, reject unusable lengths, and remove exact normalized duplicates."""
    if isinstance(min_chars, bool) or not isinstance(min_chars, int) or min_chars < 1:
        raise ValueError("min_chars must be a positive integer.")
    if max_chars is not None and (
        isinstance(max_chars, bool) or not isinstance(max_chars, int) or max_chars < min_chars
    ):
        raise ValueError("max_chars must be None or an integer >= min_chars.")
    if normalization not in {"none", "NFC", "NFKC"}:
        raise ValueError("normalization must be none, NFC, or NFKC.")
    seen = set()
    output, report = [], CorpusReport()
    for document in documents:
        report.read += 1
        if not isinstance(document, CorpusDocument) or not isinstance(document.text, str):
            raise TypeError("documents must contain CorpusDocument values with string text.")
        text = unicodedata.normalize(normalization, document.text)
        text = re.sub(r"[\t\r\n ]+", " ", text).strip()
        if not text:
            report.rejected_empty += 1
            continue
        if len(text) < min_chars:
            report.rejected_too_short += 1
            continue
        if max_chars is not None and len(text) > max_chars:
            report.rejected_too_long += 1
            continue
        key = text
        if key in seen:
            report.duplicates += 1
            continue
        seen.add(key)
        output.append(CorpusDocument(text, document.source, dict(document.metadata)))
    report.kept = len(output)
    return output, report


def mix_corpora(
    corpora: Mapping[str, list[CorpusDocument]],
    weights: Mapping[str, float],
    seed: int = 42,
    max_documents: int | None = None,
) -> list[CorpusDocument]:
    """Sample documents without replacement, choosing source streams by configured weights."""
    if not corpora or set(corpora) != set(weights):
        raise ValueError("weights must define exactly the same non-empty source keys as corpora.")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an integer.")
    if max_documents is not None and (
        isinstance(max_documents, bool) or not isinstance(max_documents, int) or max_documents < 1
    ):
        raise ValueError("max_documents must be None or a positive integer.")
    remaining = {name: list(items) for name, items in corpora.items()}
    if any(not isinstance(item, CorpusDocument) for items in remaining.values() for item in items):
        raise TypeError("Each corpus must contain CorpusDocument values.")
    for name, weight in weights.items():
        if isinstance(weight, bool) or not isinstance(weight, (int, float)) or not math.isfinite(weight) or weight <= 0:
            raise ValueError(f"Weight for {name!r} must be positive.")
    rng = random.Random(seed)
    result = []
    while any(remaining.values()) and (max_documents is None or len(result) < max_documents):
        active = [name for name, items in remaining.items() if items]
        total = sum(float(weights[name]) for name in active)
        pick = rng.random() * total
        chosen = active[-1]
        for name in active:
            pick -= float(weights[name])
            if pick < 0:
                chosen = name
                break
        result.append(remaining[chosen].pop(rng.randrange(len(remaining[chosen]))))
    return result


def split_documents(
    documents: list[CorpusDocument], validation_fraction: float = 0.02, seed: int = 42
) -> tuple[list[CorpusDocument], list[CorpusDocument]]:
    """Deterministically split deduplicated documents before tokenization."""
    if isinstance(validation_fraction, bool) or not isinstance(validation_fraction, (int, float)) or not 0 < validation_fraction < 1:
        raise ValueError("validation_fraction must be between 0 and 1.")
    if len(documents) < 2:
        raise ValueError("At least two documents are required for a train/validation split.")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an integer.")
    shuffled = list(documents)
    random.Random(seed).shuffle(shuffled)
    validation_count = max(1, round(len(shuffled) * validation_fraction))
    validation_count = min(validation_count, len(shuffled) - 1)
    return shuffled[validation_count:], shuffled[:validation_count]
