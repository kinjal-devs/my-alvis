"""Public ALVIS byte-level BPE tokenizer API."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

from .bpe import Pair, train_bpe
from .decoder import decode_ids
from .encoder import encode_bytes
from .normalization import normalize_text
from .serialization import load_model, save_model
from .special_tokens import BOS_ID, EOS_ID
from .vocabulary import Vocabulary


class Tokenizer:
    """A trainable byte-level BPE tokenizer implemented with the Python stdlib."""

    def __init__(
        self,
        vocabulary: Vocabulary | None = None,
        merges: list[tuple[Pair, int]] | None = None,
        normalization: str = "none",
    ) -> None:
        self.vocabulary = vocabulary or Vocabulary()
        self.merges = list(merges or [])
        self.normalization = normalization
        if normalization not in ("none", "NFC", "NFKC"):
            raise ValueError("Unsupported normalization mode.")

    @classmethod
    def train(
        cls,
        texts: Iterable[str],
        vocab_size: int = 1000,
        min_frequency: int = 2,
        normalization: str = "none",
    ) -> "Tokenizer":
        if vocab_size < 260:
            raise ValueError("vocab_size must be at least 260 (4 special + 256 bytes).")
        normalized = [normalize_text(text, normalization).encode("utf-8") for text in texts]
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
        normalized = normalize_text(text, self.normalization)
        ids = encode_bytes(normalized.encode("utf-8"), self.merges)
        if add_bos:
            ids.insert(0, BOS_ID)
        if add_eos:
            ids.append(EOS_ID)
        return ids

    def decode(self, token_ids: list[int], skip_special_tokens: bool = True) -> str:
        return decode_ids(token_ids, self.vocabulary, skip_special_tokens)

    def save(self, path: str | Path) -> None:
        save_model(self.vocabulary, self.merges, path)

    @classmethod
    def load(cls, path: str | Path, normalization: str | None = None) -> "Tokenizer":
        vocabulary, merges = load_model(path)
        # The normalization setting is stored by the caller/config, not inferred from token data.
        return cls(vocabulary, merges, normalization or "none")
