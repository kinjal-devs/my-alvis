"""Byte vocabulary used by the ALVIS byte-level BPE tokenizer."""

from __future__ import annotations

from typing import Iterable

from .special_tokens import NUM_SPECIAL_TOKENS, SPECIAL_TOKEN_IDS


class Vocabulary:
    """Maps token IDs to bytes; special-token IDs are reserved at the front."""

    def __init__(self) -> None:
        self._id_to_bytes: list[bytes | None] = [None] * NUM_SPECIAL_TOKENS
        self._token_to_id: dict[bytes, int] = {}
        for value in range(256):
            self.add_token(bytes((value,)))

    @classmethod
    def from_tokens(cls, tokens: Iterable[bytes]) -> "Vocabulary":
        vocab = cls()
        for token in tokens:
            vocab.add_token(token)
        return vocab

    def add_token(self, token: bytes) -> int:
        if not isinstance(token, bytes) or not token:
            raise ValueError("Vocabulary tokens must be non-empty bytes.")
        existing = self._token_to_id.get(token)
        if existing is not None:
            return existing
        token_id = len(self._id_to_bytes)
        self._id_to_bytes.append(token)
        self._token_to_id[token] = token_id
        return token_id

    def token_id(self, token: bytes) -> int:
        return self._token_to_id[token]

    def token_bytes(self, token_id: int) -> bytes:
        if token_id < NUM_SPECIAL_TOKENS or token_id >= len(self._id_to_bytes):
            raise ValueError(f"Token ID {token_id} does not represent byte data.")
        value = self._id_to_bytes[token_id]
        assert value is not None
        return value

    def __len__(self) -> int:
        return len(self._id_to_bytes)

    @property
    def size(self) -> int:
        return len(self)

    def to_dict(self) -> dict:
        return {"tokens_hex": [item.hex() if item is not None else None
                               for item in self._id_to_bytes]}

    @classmethod
    def from_dict(cls, data: dict) -> "Vocabulary":
        encoded = data.get("tokens_hex")
        if not isinstance(encoded, list) or len(encoded) < NUM_SPECIAL_TOKENS + 256:
            raise ValueError("Invalid or incomplete vocabulary data.")
        vocab = cls.__new__(cls)
        vocab._id_to_bytes = []
        vocab._token_to_id = {}
        for token_id, item in enumerate(encoded):
            if token_id < NUM_SPECIAL_TOKENS:
                if item is not None:
                    raise ValueError("Special-token slots must be empty.")
                vocab._id_to_bytes.append(None)
                continue
            if not isinstance(item, str):
                raise ValueError("Byte-token entries must be hexadecimal strings.")
            token = bytes.fromhex(item)
            if not token or token in vocab._token_to_id:
                raise ValueError("Vocabulary contains an empty or duplicate token.")
            vocab._id_to_bytes.append(token)
            vocab._token_to_id[token] = token_id
        if [vocab.token_bytes(i) for i in range(4, 260)] != [bytes((i,)) for i in range(256)]:
            raise ValueError("The first 256 byte tokens must preserve byte IDs.")
        return vocab
