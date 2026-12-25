"""Byte vocabulary used by the ALVIS byte-level BPE tokenizer."""
from __future__ import annotations

from collections.abc import Iterable

from .special_tokens import NUM_SPECIAL_TOKENS


class Vocabulary:
    """Maps stable integer IDs to byte tokens; IDs 4-259 represent bytes 0-255."""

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
        if not isinstance(token, bytes):
            raise TypeError("Vocabulary tokens must be bytes.")
        if not token:
            raise ValueError("Vocabulary tokens must not be empty.")
        existing = self._token_to_id.get(token)
        if existing is not None:
            return existing
        token_id = len(self._id_to_bytes)
        self._id_to_bytes.append(token)
        self._token_to_id[token] = token_id
        return token_id

    def token_id(self, token: bytes) -> int:
        """Return the ID for an existing byte token."""
        if not isinstance(token, bytes):
            raise TypeError("Vocabulary tokens must be bytes.")
        try:
            return self._token_to_id[token]
        except KeyError as exc:
            raise KeyError("Token is not present in the vocabulary.") from exc

    def token_bytes(self, token_id: int) -> bytes:
        """Return the byte sequence represented by an ordinary token ID."""
        if isinstance(token_id, bool) or not isinstance(token_id, int):
            raise TypeError("Token ID must be an integer.")
        if token_id < NUM_SPECIAL_TOKENS or token_id >= len(self._id_to_bytes):
            raise ValueError(f"Token ID {token_id} does not represent byte data.")
        value = self._id_to_bytes[token_id]
        if value is None:
            raise ValueError(f"Token ID {token_id} has no byte representation.")
        return value

    # Explicit names make both directions of the vocabulary mapping discoverable.
    def token_to_id(self, token: bytes) -> int:
        """Map a byte token to its stable integer ID."""
        return self.token_id(token)

    def id_to_token(self, token_id: int) -> bytes:
        """Map an ordinary token ID back to its byte token."""
        return self.token_bytes(token_id)

    def __len__(self) -> int:
        return len(self._id_to_bytes)

    @property
    def size(self) -> int:
        return len(self)

    def to_dict(self) -> dict[str, list[str | None]]:
        return {"tokens_hex": [item.hex() if item is not None else None for item in self._id_to_bytes]}

    @classmethod
    def from_dict(cls, data: dict) -> "Vocabulary":
        if not isinstance(data, dict):
            raise ValueError("Vocabulary data must be a JSON object.")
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
            try:
                token = bytes.fromhex(item)
            except ValueError as exc:
                raise ValueError(f"Vocabulary entry {token_id} is not valid hexadecimal.") from exc
            if not token or token.hex() != item.lower():
                raise ValueError(f"Vocabulary entry {token_id} must be canonical non-empty hex.")
            if token in vocab._token_to_id:
                raise ValueError("Vocabulary contains duplicate byte tokens.")
            vocab._id_to_bytes.append(token)
            vocab._token_to_id[token] = token_id
        expected = [bytes((value,)) for value in range(256)]
        actual = vocab._id_to_bytes[NUM_SPECIAL_TOKENS:NUM_SPECIAL_TOKENS + 256]
        if actual != expected:
            raise ValueError("The first 256 byte tokens must preserve byte IDs.")
        return vocab
