"""Traceable retrieval over explicitly supplied knowledge documents."""
from .engine import (
    DEFAULT_CHUNK_SIZE, DEFAULT_OVERLAP, MAX_DOCUMENTS, MAX_RESULTS,
    KnowledgeIndex, IndexStats, tokenize,
)
from .models import IngestionResult, KnowledgeChunk, KnowledgeDocument, RetrievalResult
from .persistence import SCHEMA_VERSION, load_index, save_index

__all__ = [
    "DEFAULT_CHUNK_SIZE", "DEFAULT_OVERLAP", "MAX_DOCUMENTS", "MAX_RESULTS",
    "IngestionResult", "IndexStats", "KnowledgeChunk", "KnowledgeDocument",
    "KnowledgeIndex", "RetrievalResult", "SCHEMA_VERSION", "load_index",
    "save_index", "tokenize",
]
