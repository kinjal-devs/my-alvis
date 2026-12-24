"""Versioned JSON persistence for conversation context snapshots."""
from __future__ import annotations
import json
import os
import tempfile
from pathlib import Path
from typing import Any
from .models import ContextMessage, ConversationContext, SCHEMA_VERSION

MAX_CONTEXT_FILE_BYTES = 10 * 1024 * 1024

def _parse_message(data: Any) -> ContextMessage:
    if not isinstance(data, dict):
        raise ValueError("each serialized message must be an object.")
    allowed = {"id", "role", "content", "created_at", "metadata", "priority", "pinned", "turn_index"}
    if set(data) - allowed:
        raise ValueError("serialized message contains unsupported fields.")
    required = {"id", "role", "content", "created_at"}
    if not required.issubset(data):
        raise ValueError("serialized message is missing required fields.")
    return ContextMessage(id=data["id"], role=data["role"], content=data["content"],
                          created_at=data["created_at"], metadata=data.get("metadata", {}),
                          priority=data.get("priority", 50), pinned=data.get("pinned", False),
                          turn_index=data.get("turn_index"))

def save_context(context: ConversationContext, path: str | Path) -> None:
    """Atomically save a JSON snapshot; never uses pickle or executable formats."""
    if not isinstance(context, ConversationContext):
        raise TypeError("context must be a ConversationContext.")
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(context.to_dict(), ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    if len(payload.encode("utf-8")) > MAX_CONTEXT_FILE_BYTES:
        raise ValueError("context snapshot exceeds the maximum supported file size.")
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

def load_context(path: str | Path) -> ConversationContext:
    """Load and validate a versioned JSON snapshot."""
    source = Path(path)
    if source.stat().st_size > MAX_CONTEXT_FILE_BYTES:
        raise ValueError("context snapshot exceeds the maximum supported file size.")
    with source.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict):
        raise ValueError("context snapshot must be a JSON object.")
    allowed = {"schema_version", "conversation_id", "created_at", "updated_at", "messages"}
    if set(data) - allowed:
        raise ValueError("context snapshot contains unsupported fields.")
    if data.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(f"unsupported context schema version: {data.get('schema_version')!r}.")
    messages = data.get("messages")
    if not isinstance(messages, list):
        raise ValueError("context messages must be a JSON array.")
    return ConversationContext(conversation_id=data["conversation_id"],
                               messages=tuple(_parse_message(item) for item in messages),
                               schema_version=data["schema_version"],
                               created_at=data["created_at"], updated_at=data["updated_at"])
