"""Versioned, bounded, atomic JSON persistence for indexed source documents."""
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any

from .engine import KnowledgeIndex
from .models import KnowledgeDocument

SCHEMA_VERSION = 1
MAX_INDEX_FILE_BYTES = 25 * 1024 * 1024


def save_index(index: KnowledgeIndex, path: str | Path) -> None:
    if not isinstance(index, KnowledgeIndex):
        raise TypeError("index must be a KnowledgeIndex.")
    payload = json.dumps({
        "schema_version": SCHEMA_VERSION,
        "chunk_size": index.chunk_size,
        "overlap": index.overlap,
        "documents": [document.to_dict() for document in index.documents],
    }, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    if len(payload.encode("utf-8")) > MAX_INDEX_FILE_BYTES:
        raise ValueError("knowledge index exceeds the maximum supported file size.")
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=destination.parent,
                                         prefix=f".{destination.name}.", suffix=".tmp",
                                         delete=False) as handle:
            temporary_path = handle.name
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, destination)
        temporary_path = None
    finally:
        if temporary_path is not None:
            try:
                os.unlink(temporary_path)
            except FileNotFoundError:
                pass


def load_index(path: str | Path) -> KnowledgeIndex:
    source = Path(path)
    if source.stat().st_size > MAX_INDEX_FILE_BYTES:
        raise ValueError("knowledge index exceeds the maximum supported file size.")
    with source.open("r", encoding="utf-8") as handle:
        data: Any = json.load(handle)
    if not isinstance(data, dict) or set(data) != {"schema_version", "chunk_size", "overlap", "documents"}:
        raise ValueError("index snapshot contains unsupported or missing fields.")
    if data["schema_version"] != SCHEMA_VERSION:
        raise ValueError(f"unsupported knowledge index schema: {data['schema_version']!r}.")
    if not isinstance(data["documents"], list):
        raise ValueError("documents must be a JSON array.")
    documents = (KnowledgeDocument.from_dict(item) for item in data["documents"])
    return KnowledgeIndex(documents, chunk_size=data["chunk_size"], overlap=data["overlap"])
