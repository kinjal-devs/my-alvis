"""Public ALVIS byte-level BPE tokenizer API."""
from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

from .bpe import Pair, train_bpe
from .decoder import decode_ids
from .encoder import encode_bytes
from .normalization import normalize_text
from .serialization import _validate_merges, load_model, save_model
from .special_tokens import BOS_ID, EOS_ID
from .vocabulary import Vocabulary


class Tokenizer:
    """Trainable byte-level BPE tokenizer implemented with the Python stdlib.

    A fresh instance is a lossless UTF-8 byte tokenizer. Calling train() learns
    merges from a corpus. The four special IDs are reserved and never emitted
    by ordinary text encoding.
    """

    def __init__(
        self,
        vocabulary: Vocabulary | None = None,
        merges: list[tuple[Pair, int]] | None = None,
        normalization: str = "none",
    ) -> None:
        self.vocabulary = vocabulary if vocabulary is not None else Vocabulary()
        self.merges = list(merges) if merges is not None else []
        self.normalization = normalization
        if not isinstance(normalization, str) or normalization not in ("none", "NFC", "NFKC"):
            raise ValueError("Unsupported normalization mode.")
        if not isinstance(self.vocabulary, Vocabulary):
            raise TypeError("vocabulary must be a Vocabulary instance.")
        _validate_merges(self.vocabulary, self.merges)

    @classmethod
    def train(
        cls,
        texts: Iterable[str],
        vocab_size: int = 1000,
        min_frequency: int = 2,
        normalization: str = "none",
    ) -> "Tokenizer":
        if isinstance(vocab_size, bool) or not isinstance(vocab_size, int):
            raise TypeError("vocab_size must be an integer.")
        if vocab_size < 260:
            raise ValueError("vocab_size must be at least 260 (4 special + 256 bytes).")
        if not isinstance(normalization, str) or normalization not in ("none", "NFC", "NFKC"):
            raise ValueError("Unsupported normalization mode.")
        if isinstance(texts, (str, bytes, bytearray)):
            raise TypeError("texts must be an iterable of strings, not a single string or bytes value.")
        normalized: list[bytes] = []
        try:
            iterator = iter(texts)
        except TypeError as exc:
            raise TypeError("texts must be an iterable of strings.") from exc
        for text in iterator:
            normalized.append(normalize_text(text, normalization).encode("utf-8"))
        vocabulary = Vocabulary()
        merges = train_bpe(
            normalized,
            vocabulary,
            num_merges=vocab_size - 260,
            min_frequency=min_frequency,
        )
        return cls(vocabulary, merges, normalization)

    @property
    def vocab_size(self) -> int:
        return self.vocabulary.size

    def encode(self, text: str, add_bos: bool = False, add_eos: bool = False) -> list[int]:
        if not isinstance(add_bos, bool) or not isinstance(add_eos, bool):
            raise TypeError("add_bos and add_eos must be booleans.")
        normalized = normalize_text(text, self.normalization)
        ids = encode_bytes(normalized.encode("utf-8"), self.merges)
        if add_bos:
            ids.insert(0, BOS_ID)
        if add_eos:
            ids.append(EOS_ID)
        return ids

    def decode(self, token_ids: Iterable[int], skip_special_tokens: bool = True) -> str:
        return decode_ids(token_ids, self.vocabulary, skip_special_tokens)

    def save(self, path: str | Path) -> None:
        save_model(self.vocabulary, self.merges, path, self.normalization)

    @classmethod
    def load(cls, path: str | Path) -> "Tokenizer":
        vocabulary, merges, normalization = load_model(path)
        return cls(vocabulary, merges, normalization)
