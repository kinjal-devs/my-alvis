"""Bounded lexical knowledge retrieval over explicitly supplied documents."""
from __future__ import annotations

import hashlib
import math
import unicodedata
from collections import Counter
from dataclasses import dataclass
from typing import Iterable

from .models import IngestionResult, KnowledgeChunk, KnowledgeDocument, RetrievalResult

MAX_DOCUMENTS = 5_000
MAX_CHUNKS = 50_000
MAX_QUERY_CHARS = 512
MAX_RESULTS = 20
DEFAULT_CHUNK_SIZE = 1_200
DEFAULT_OVERLAP = 150


def tokenize(text: str) -> tuple[str, ...]:
    """Unicode-aware, dependency-free lexical tokenization."""
    tokens: list[str] = []
    current: list[str] = []
    for character in text:
        category = unicodedata.category(character)
        if category[0] in {"L", "N"} or (category[0] == "M" and current):
            current.append(character)
        elif current:
            tokens.append("".join(current).casefold())
            current = []
    if current:
        tokens.append("".join(current).casefold())
    return tuple(tokens)


def _content_hash(content: str) -> str:
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def _split_document(document: KnowledgeDocument, chunk_size: int,
                    overlap: int) -> tuple[KnowledgeChunk, ...]:
    content = document.content
    chunks: list[KnowledgeChunk] = []
    start = 0
    while start < len(content):
        hard_end = min(len(content), start + chunk_size)
        end = hard_end
        if hard_end < len(content):
            boundary = content.rfind("\n", start + chunk_size // 2, hard_end)
            if boundary < 0:
                boundary = content.rfind(" ", start + chunk_size // 2, hard_end)
            if boundary > start:
                end = boundary
        if end <= start:
            end = hard_end
        text = content[start:end].strip()
        if text:
            left_trim = len(content[start:end]) - len(content[start:end].lstrip())
            right_trim = len(content[start:end].rstrip())
            actual_start = start + left_trim
            actual_end = start + right_trim
            chunks.append(KnowledgeChunk(
                id=f"{document.id}:{len(chunks)}", document_id=document.id,
                title=document.title, source=document.source, source_uri=document.source_uri,
                text=text, start=actual_start, end=actual_end, tags=document.tags,
            ))
        if end >= len(content):
            break
        next_start = max(start + 1, end - overlap)
        start = next_start
    return tuple(chunks)


@dataclass(frozen=True)
class IndexStats:
    document_count: int
    chunk_count: int
    vocabulary_size: int


class KnowledgeIndex:
    """Small local BM25-style index. It never downloads or executes source URLs."""
    def __init__(self, documents: Iterable[KnowledgeDocument] = (), *,
                 chunk_size: int = DEFAULT_CHUNK_SIZE,
                 overlap: int = DEFAULT_OVERLAP) -> None:
        if isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or chunk_size < 100:
            raise ValueError("chunk_size must be an integer of at least 100.")
        if isinstance(overlap, bool) or not isinstance(overlap, int) or not 0 <= overlap < chunk_size:
            raise ValueError("overlap must be a non-negative integer smaller than chunk_size.")
        self.chunk_size = chunk_size
        self.overlap = overlap
        self._documents: dict[str, KnowledgeDocument] = {}
        self._chunks: list[KnowledgeChunk] = []
        self._hashes: dict[str, str] = {}
        for document in documents:
            result = self.add_document(document)
            if result.outcome == "duplicate":
                continue

    @property
    def documents(self) -> tuple[KnowledgeDocument, ...]:
        return tuple(self._documents.values())

    @property
    def chunks(self) -> tuple[KnowledgeChunk, ...]:
        return tuple(self._chunks)

    @property
    def stats(self) -> IndexStats:
        vocabulary = {term for chunk in self._chunks for term in tokenize(chunk.text)}
        return IndexStats(len(self._documents), len(self._chunks), len(vocabulary))

    def add_document(self, document: KnowledgeDocument) -> IngestionResult:
        if not isinstance(document, KnowledgeDocument):
            raise TypeError("document must be a KnowledgeDocument.")
        if document.id in self._documents:
            raise ValueError(f"duplicate document id: {document.id}")
        digest = _content_hash(document.content)
        duplicate_id = self._hashes.get(digest)
        if duplicate_id is not None:
            return IngestionResult("duplicate", None, 0, duplicate_id)
        if len(self._documents) >= MAX_DOCUMENTS:
            raise ValueError("maximum document capacity reached.")
        new_chunks = _split_document(document, self.chunk_size, self.overlap)
        if len(self._chunks) + len(new_chunks) > MAX_CHUNKS:
            raise ValueError("maximum chunk capacity reached.")
        self._documents[document.id] = document
        self._hashes[digest] = document.id
        self._chunks.extend(new_chunks)
        return IngestionResult("indexed", document.id, len(new_chunks))

    def remove_document(self, document_id: str) -> bool:
        document = self._documents.pop(document_id, None)
        if document is None:
            return False
        self._hashes.pop(_content_hash(document.content), None)
        self._chunks = [chunk for chunk in self._chunks if chunk.document_id != document_id]
        return True

    def search(self, query: str, *, limit: int = 5,
               source: str | None = None, tags: Iterable[str] = (),
               min_score: float = 0.0) -> tuple[RetrievalResult, ...]:
        if not isinstance(query, str) or len(query) > MAX_QUERY_CHARS:
            raise ValueError(f"query must be a string of at most {MAX_QUERY_CHARS} characters.")
        if isinstance(limit, bool) or not isinstance(limit, int) or not 0 <= limit <= MAX_RESULTS:
            raise ValueError(f"limit must be an integer from 0 to {MAX_RESULTS}.")
        if source is not None and not isinstance(source, str):
            raise TypeError("source must be a string or None.")
        if isinstance(min_score, bool) or not isinstance(min_score, (int, float)) or not 0 <= min_score:
            raise ValueError("min_score must be a non-negative number.")
        required_tags = set(tags)
        if not all(isinstance(tag, str) for tag in required_tags):
            raise TypeError("tags must contain strings.")
        terms = Counter(tokenize(query))
        if not terms or limit == 0 or not self._chunks:
            return ()
        candidate_chunks = [
            chunk for chunk in self._chunks
            if (source is None or chunk.source == source)
            and required_tags.issubset(set(chunk.tags))
        ]
        if not candidate_chunks:
            return ()
        document_frequency: Counter[str] = Counter()
        tokenized: dict[str, Counter[str]] = {}
        for chunk in candidate_chunks:
            counts = Counter(tokenize(chunk.text))
            tokenized[chunk.id] = counts
            document_frequency.update(counts.keys())
        total = len(candidate_chunks)
        average_length = sum(sum(counts.values()) for counts in tokenized.values()) / total
        average_length = max(average_length, 1.0)
        k1, b = 1.5, 0.75
        results: list[RetrievalResult] = []
        for chunk in candidate_chunks:
            counts = tokenized[chunk.id]
            length = sum(counts.values())
            score = 0.0
            matched: list[str] = []
            for term, query_frequency in terms.items():
                frequency = counts.get(term, 0)
                if not frequency:
                    continue
                matched.append(term)
                idf = math.log(1.0 + (total - document_frequency[term] + 0.5)
                               / (document_frequency[term] + 0.5))
                denominator = frequency + k1 * (1.0 - b + b * length / average_length)
                score += idf * (frequency * (k1 + 1.0) / denominator) * (1.0 + math.log(query_frequency))
            if score >= min_score and matched:
                results.append(RetrievalResult(chunk, round(score, 8), tuple(sorted(matched))))
        results.sort(key=lambda item: (item.score, item.chunk.document_id, item.chunk.start), reverse=True)
        return tuple(results[:limit])
