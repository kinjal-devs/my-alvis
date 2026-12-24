"""Token-ID-to-text decoding helpers."""
from __future__ import annotations
from collections.abc import Iterable
from .special_tokens import ID_TO_SPECIAL_TOKEN, NUM_SPECIAL_TOKENS
from .vocabulary import Vocabulary

def decode_ids(token_ids: Iterable[int], vocabulary: Vocabulary, skip_special_tokens: bool = True) -> str:
    """Decode IDs, preserving UTF-8 sequences across ordinary BPE tokens.

    Special tokens form explicit boundaries. They are omitted by default or
    rendered using their readable spellings when skip_special_tokens is false.
    """
    if not isinstance(skip_special_tokens, bool):
        raise TypeError("skip_special_tokens must be a boolean.")
    output: list[str] = []
    pending = bytearray()
    def flush_bytes() -> None:
        if pending:
            output.append(bytes(pending).decode("utf-8", errors="replace"))
            pending.clear()
    for token_id in token_ids:
        if isinstance(token_id, bool) or not isinstance(token_id, int):
            raise TypeError("Token IDs must be integers.")
        if token_id < 0 or token_id >= vocabulary.size:
            raise ValueError(f"Unknown token ID: {token_id}")
        if token_id < NUM_SPECIAL_TOKENS:
            flush_bytes()
            if not skip_special_tokens:
                output.append(ID_TO_SPECIAL_TOKEN[token_id])
        else:
            pending.extend(vocabulary.token_bytes(token_id))
    flush_bytes()
    return "".join(output)
