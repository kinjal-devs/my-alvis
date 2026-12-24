"""Token-ID-to-text decoding helpers."""

from .special_tokens import ID_TO_SPECIAL_TOKEN, NUM_SPECIAL_TOKENS
from .vocabulary import Vocabulary


def decode_ids(
    token_ids: list[int],
    vocabulary: Vocabulary,
    skip_special_tokens: bool = True,
) -> str:
    output = bytearray()
    pieces: list[str] = []
    for token_id in token_ids:
        if token_id < 0 or token_id >= vocabulary.size:
            raise ValueError(f"Unknown token ID: {token_id}")
        if token_id < NUM_SPECIAL_TOKENS:
            if not skip_special_tokens:
                pieces.append(ID_TO_SPECIAL_TOKEN[token_id])
            continue
        output.extend(vocabulary.token_bytes(token_id))
    byte_text = bytes(output).decode("utf-8", errors="replace")
    return "".join(pieces[:0]) + byte_text if skip_special_tokens else _interleave_specials(token_ids, vocabulary)


def _interleave_specials(token_ids: list[int], vocabulary: Vocabulary) -> str:
    parts: list[str] = []
    pending = bytearray()
    for token_id in token_ids:
        if token_id < NUM_SPECIAL_TOKENS:
            if pending:
                parts.append(bytes(pending).decode("utf-8", errors="replace"))
                pending.clear()
            parts.append(ID_TO_SPECIAL_TOKEN[token_id])
        else:
            pending.extend(vocabulary.token_bytes(token_id))
    if pending:
        parts.append(bytes(pending).decode("utf-8", errors="replace"))
    return "".join(parts)
