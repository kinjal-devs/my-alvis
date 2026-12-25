"""Tokenized-document persistence and causal language-model stream loading."""
from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile
from collections.abc import Iterable


def tokenize_documents(documents, tokenizer) -> list[dict]:
    """Encode each document with explicit BOS/EOS framing and preserve provenance."""
    output = []
    for document in documents:
        ids = tokenizer.encode(document.text, add_bos=True, add_eos=True)
        if not ids or any(isinstance(token, bool) or not isinstance(token, int) or token < 0 for token in ids):
            raise ValueError("Tokenizer returned an invalid token sequence.")
        output.append({"token_ids": ids, "source": document.source, "metadata": document.metadata})
    return output


def write_tokenized_jsonl(path: str | Path, rows: Iterable[dict]) -> int:
    """Atomically write one tokenized document per UTF-8 JSONL record."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=path.name, suffix=".tmp", dir=path.parent)
    count = 0
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            for row in rows:
                ids = row.get("token_ids") if isinstance(row, dict) else None
                if not isinstance(ids, list) or not ids or any(
                    isinstance(token, bool) or not isinstance(token, int) or token < 0 for token in ids
                ):
                    raise ValueError("Each row must contain a non-empty list of non-negative integer token_ids.")
                handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
                count += 1
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
    return count


def load_tokenized_stream(path: str | Path) -> list[int]:
    """Read tokenized documents into one stream; BOS/EOS IDs preserve document boundaries."""
    token_ids = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid tokenized JSONL at line {line_number}.") from exc
            ids = row.get("token_ids") if isinstance(row, dict) else None
            if not isinstance(ids, list) or not ids or any(
                isinstance(token, bool) or not isinstance(token, int) or token < 0 for token in ids
            ):
                raise ValueError(f"Invalid token_ids at line {line_number}.")
            token_ids.extend(ids)
    if len(token_ids) < 2:
        raise ValueError("Tokenized stream must contain at least two tokens.")
    return token_ids
