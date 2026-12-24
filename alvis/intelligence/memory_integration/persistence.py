"""Versioned, size-bounded JSON persistence for semantic memory."""
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any

from .models import MemoryRecord, SCHEMA_VERSION
from .store import MAX_RECORDS, MemoryStore

MAX_MEMORY_FILE_BYTES = 10 * 1024 * 1024


def save_memory(store: MemoryStore, path: str | Path) -> None:
    """Atomically save memory as JSON; never uses pickle or executable formats."""
    if not isinstance(store, MemoryStore):
        raise TypeError("store must be a MemoryStore.")
    payload = json.dumps({"schema_version": SCHEMA_VERSION,
                          "records": [record.to_dict() for record in store.records]},
                         ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    if len(payload.encode("utf-8")) > MAX_MEMORY_FILE_BYTES:
        raise ValueError("memory snapshot exceeds the maximum supported file size.")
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


def load_memory(path: str | Path) -> MemoryStore:
    """Load and strictly validate a versioned memory snapshot."""
    source = Path(path)
    if source.stat().st_size > MAX_MEMORY_FILE_BYTES:
        raise ValueError("memory snapshot exceeds the maximum supported file size.")
    with source.open("r", encoding="utf-8") as handle:
        data: Any = json.load(handle)
    if not isinstance(data, dict) or set(data) != {"schema_version", "records"}:
        raise ValueError("memory snapshot must contain only schema_version and records.")
    if data["schema_version"] != SCHEMA_VERSION:
        raise ValueError(f"unsupported memory schema version: {data['schema_version']!r}.")
    records = data["records"]
    if not isinstance(records, list):
        raise ValueError("memory records must be a JSON array.")
    if len(records) > MAX_RECORDS:
        raise ValueError("memory snapshot exceeds the maximum record count.")
    return MemoryStore(MemoryRecord.from_dict(item) for item in records)
