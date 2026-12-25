# ALVIS Tokenizer

A dependency-free, trainable byte-level BPE tokenizer for the standalone general-purpose language model.

## Design

- Stable reserved IDs: PAD=0, BOS=1, EOS=2, UNK=3.
- Complete byte coverage: IDs 4-259 represent all 256 byte values. Any Unicode string can be encoded as UTF-8 without an unknown-byte fallback.
- Byte Pair Encoding learns frequent adjacent byte-token pairs from a corpus.
- Deterministic training: highest-frequency pair wins; ties are broken lexicographically.
- Explicit normalization: none (default), NFC, or NFKC. Normalization is opt-in and stored in the model file.
- Explicit bidirectional vocabulary API: `token_to_id(bytes)` and `id_to_token(id)`.
- Safe persistence: versioned JSON, vocabulary and merge validation, and atomic file replacement.
- No runtime dependencies: Python standard library only.

This implementation chooses byte-level BPE rather than SentencePiece. SentencePiece is an alternative tokenizer-training framework, not a second algorithm that must be mixed into this implementation. The tokenizer is not claimed to be compatible with GPT-2, tiktoken, SentencePiece, or another vendor tokenizer. A model must always be trained and used with its exact tokenizer vocabulary and merge table.

## Quick start

    from alvis.brain.tokenizer import Tokenizer

    tokenizer = Tokenizer.train(
        ["hello world", "hello ALVIS", "ALVIS learns byte pair encoding"],
        vocab_size=1000,
        min_frequency=2,
    )

    ids = tokenizer.encode("Hello, नमस्ते 🌍", add_bos=True, add_eos=True)
    text = tokenizer.decode(ids)
    assert text == "Hello, नमस्ते 🌍"

    tokenizer.save("artifacts/alvis-tokenizer.json")
    restored = Tokenizer.load("artifacts/alvis-tokenizer.json")
    assert restored.decode(restored.encode(text)) == text

A new Tokenizer() uses byte tokens only and can encode/decode without training. Training adds merges and may reduce sequence lengths for patterns represented in the training corpus.

## API

- `Tokenizer()` constructs the lossless base byte tokenizer.
- `Tokenizer.train(texts, vocab_size=1000, min_frequency=2, normalization="none")` learns BPE merges from an iterable of texts.
- `encode(text, add_bos=False, add_eos=False)` returns integer token IDs.
- `decode(token_ids, skip_special_tokens=True)` reconstructs text.
- `Vocabulary.token_to_id(token_bytes)` maps bytes to an ID.
- `Vocabulary.id_to_token(token_id)` maps an ordinary ID to bytes.
- `save(path)` and `Tokenizer.load(path)` persist and restore a complete tokenizer.
- `vocab_size` returns the actual number of IDs, including reserved special-token slots.

The requested vocabulary size is an upper bound: training stops early when no pair meets `min_frequency`.

## Special tokens and unknown input

| ID | Token | Purpose |
|---:|---|---|
| 0 | <|pad|> | Batch padding (reserved; not automatically inserted) |
| 1 | <|bos|> | Beginning of sequence |
| 2 | <|eos|> | End of sequence |
| 3 | <|unk|> | Reserved compatibility slot |

BOS and EOS are inserted only when requested. Literal text that happens to look like a special-token spelling is encoded as ordinary UTF-8 bytes; it is not interpreted as control data. UNK is reserved but is not emitted for ordinary text: byte-level coverage represents every possible UTF-8 byte, so there are no out-of-vocabulary text bytes.

## Normalization

- `none` preserves exact input code points (default).
- `NFC` applies canonical Unicode composition.
- `NFKC` applies compatibility normalization and can change text semantics.

Choose one policy for a model's entire training and inference lifecycle. The setting is persisted with the model.

## Tests

From the repository root:

    python -m unittest discover -s alvis/brain/tokenizer/tests -v

The suite covers BPE learning and determinism, bidirectional vocabulary mapping, all-byte coverage, Unicode round trips, special-token behavior, normalization persistence, invalid inputs, and corrupted model files.

## Current limitations and production gates

- This is a correctness-first reference implementation; pure-Python BPE training is not optimized for very large corpora.
- There is no GPT-style regex pre-tokenizer, dropout, streaming encoder, batch API, or incremental streaming decoder yet.
- The tokenizer has not been trained on a large representative corpus and is not ready to define a production model vocabulary.
- The future Brain embedding layer must consume the exact same tokenizer IDs and vocabulary size; that integration belongs to the Embeddings subsystem.
- Do not change token IDs, normalization policy, or serialization format casually after model weights depend on them. Any incompatible change requires an explicit format/version migration.

## Acceptance checklist

- [x] Text normalization is explicit and persisted.
- [x] Vocabulary design and stable special-token IDs are defined.
- [x] Token-to-ID and ID-to-token mappings are implemented.
- [x] Byte-level BPE subword training and application are implemented.
- [x] Special-token and unknown-byte behavior is defined.
- [x] Encoding and decoding support Unicode round trips.
- [x] Versioned tokenizer serialization validates vocabulary and merges.
- [x] Unit, validation, determinism, and round-trip tests are included.
- [ ] Embedding-layer integration uses this exact vocabulary (separate subsystem integration gate).
