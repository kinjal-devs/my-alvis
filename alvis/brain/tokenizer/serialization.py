"""Versioned JSON serialization for ALVIS tokenizer models."""
from __future__ import annotations
import json
import os
import tempfile
from pathlib import Path
from .special_tokens import NUM_SPECIAL_TOKENS
from .vocabulary import Vocabulary

FORMAT_VERSION = 1
FORMAT_NAME = "alvis-byte-bpe"

def _validate_merges(vocabulary: Vocabulary, merges: list[tuple[tuple[int, int], int]]) -> None:
    available_ids = set(range(NUM_SPECIAL_TOKENS + 256))
    next_new_id = NUM_SPECIAL_TOKENS + 256
    for index, item in enumerate(merges):
        if not isinstance(item, (tuple, list)) or len(item) != 2:
            raise ValueError(f"Invalid BPE merge at position {index}.")
        pair, token_id = item
        if not isinstance(pair, (tuple, list)) or len(pair) != 2:
            raise ValueError(f"Invalid BPE pair at position {index}.")
        left, right = pair
        values = (left, right, token_id)
        if any(isinstance(value, bool) or not isinstance(value, int) for value in values):
            raise ValueError(f"BPE merge {index} must contain integer IDs.")
        if left not in available_ids or right not in available_ids:
            raise ValueError(f"BPE merge {index} references a token not created earlier.")
        if token_id < NUM_SPECIAL_TOKENS + 256 or token_id >= vocabulary.size:
            raise ValueError(f"BPE merge {index} has an invalid output token ID.")
        try:
            expected = vocabulary.token_bytes(left) + vocabulary.token_bytes(right)
            actual = vocabulary.token_bytes(token_id)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"BPE merge {index} references an invalid token ID.") from exc
        if actual != expected:
            raise ValueError(f"BPE merge {index} does not match its vocabulary token.")
        if token_id not in available_ids:
            if token_id != next_new_id:
                raise ValueError(f"BPE merge {index} introduces tokens out of vocabulary order.")
            available_ids.add(token_id)
            next_new_id += 1

def save_model(vocabulary: Vocabulary, merges: list[tuple[tuple[int, int], int]], path: str | Path, normalization: str = "none") -> None:
    if not isinstance(vocabulary, Vocabulary):
        raise TypeError("vocabulary must be a Vocabulary instance.")
    if normalization not in ("none", "NFC", "NFKC"):
        raise ValueError("Invalid tokenizer normalization setting.")
    _validate_merges(vocabulary, merges)
    payload = {
        "format": FORMAT_NAME,
        "version": FORMAT_VERSION,
        "normalization": normalization,
        "vocabulary": vocabulary.to_dict(),
        "merges": [{"pair": list(pair), "token_id": token_id} for pair, token_id in merges],
    }
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary_name = None
    try:
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=destination.parent, delete=False) as handle:
            temporary_name = handle.name
            json.dump(payload, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
        os.replace(temporary_name, destination)
    finally:
        if temporary_name and os.path.exists(temporary_name):
            os.unlink(temporary_name)

def load_model(path: str | Path) -> tuple[Vocabulary, list[tuple[tuple[int, int], int]], str]:
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Could not read a valid tokenizer model: {exc}") from exc
    if not isinstance(payload, dict):
        raise ValueError("Tokenizer model must be a JSON object.")
    if payload.get("format") != FORMAT_NAME or payload.get("version") != FORMAT_VERSION:
        raise ValueError("Unsupported or invalid ALVIS tokenizer model format.")
    normalization = payload.get("normalization", "none")
    if normalization not in ("none", "NFC", "NFKC"):
        raise ValueError("Invalid tokenizer normalization setting.")
    try:
        vocabulary = Vocabulary.from_dict(payload["vocabulary"])
        raw_merges = payload["merges"]
    except KeyError as exc:
        raise ValueError(f"Tokenizer model is missing required field: {exc.args[0]}") from exc
    if not isinstance(raw_merges, list):
        raise ValueError("Tokenizer merges must be a JSON array.")
    merges: list[tuple[tuple[int, int], int]] = []
    for index, item in enumerate(raw_merges):
        if not isinstance(item, dict) or set(item) != {"pair", "token_id"}:
            raise ValueError(f"Invalid BPE merge record at position {index}.")
        pair = item["pair"]
        token_id = item["token_id"]
        if not isinstance(pair, list) or len(pair) != 2:
            raise ValueError(f"Invalid BPE merge pair at position {index}.")
        if any(isinstance(value, bool) or not isinstance(value, int) for value in pair + [token_id]):
            raise ValueError(f"BPE merge {index} must contain integer IDs.")
        merges.append(((pair[0], pair[1]), token_id))
    _validate_merges(vocabulary, merges)
    return vocabulary, merges, normalization
