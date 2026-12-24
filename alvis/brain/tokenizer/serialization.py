"""Versioned JSON serialization for ALVIS tokenizer models."""

from __future__ import annotations

import json
from pathlib import Path

from .vocabulary import Vocabulary

FORMAT_VERSION = 1


def save_model(
    vocabulary: Vocabulary,
    merges: list[tuple[tuple[int, int], int]],
    path: str | Path,
    normalization: str = "none",
) -> None:
    payload = {
        "format": "alvis-byte-bpe",
        "version": FORMAT_VERSION,
        "normalization": normalization,
        "vocabulary": vocabulary.to_dict(),
        "merges": [{"pair": list(pair), "token_id": token_id} for pair, token_id in merges],
    }
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def load_model(
    path: str | Path,
) -> tuple[Vocabulary, list[tuple[tuple[int, int], int]], str]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if payload.get("format") != "alvis-byte-bpe" or payload.get("version") != FORMAT_VERSION:
        raise ValueError("Unsupported or invalid ALVIS tokenizer model format.")
    normalization = payload.get("normalization", "none")
    if normalization not in ("none", "NFC", "NFKC"):
        raise ValueError("Invalid tokenizer normalization setting.")

    vocabulary = Vocabulary.from_dict(payload["vocabulary"])
    merges = []
    for item in payload["merges"]:
        pair = item["pair"]
        token_id = item["token_id"]
        if len(pair) != 2 or not all(isinstance(value, int) for value in pair):
            raise ValueError("Invalid BPE merge pair.")
        if not isinstance(token_id, int) or token_id < 260 or token_id >= vocabulary.size:
            raise ValueError("Invalid BPE merged-token ID.")
        merges.append(((pair[0], pair[1]), token_id))
    return vocabulary, merges, normalization
