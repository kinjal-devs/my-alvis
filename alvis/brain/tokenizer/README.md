# ALVIS Tokenizer

A dependency-free, trainable byte-level BPE tokenizer for the ALVIS Brain.

## Design

- Stable reserved IDs: PAD=0, BOS=1, EOS=2, UNK=3.
- Complete byte coverage: IDs 4-259 represent all 256 byte values. Any Unicode string can be encoded as UTF-8 without an unknown-byte fallback.
- Byte Pair Encoding learns frequent adjacent byte-token pairs from a corpus.
- Deterministic training: highest-frequency pair wins; ties are broken lexicographically.
- Explicit preprocessing pipeline validates Unicode scalar text and applies the configured normalization (none by default, NFC, or NFKC). It preserves whitespace, punctuation, and casing; normalization is stored in the model file.
- Explicit OOV policy: byte-level text encoding never emits UNK because all 256 byte values are covered. Direct vocabulary lookups can either raise (default) or resolve to the reserved UNK ID.
- Safe persistence: versioned JSON, vocabulary and merge validation, and atomic file replacement.
- No runtime dependencies: Python standard library only.

This is ALVIS's initial tokenizer implementation, not a claim of compatibility with GPT-2, tiktoken, SentencePiece, or another vendor tokenizer. A model must always be trained and used with its exact tokenizer vocabulary and merge table.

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

- Tokenizer() constructs the lossless base byte tokenizer.
- Tokenizer.train(texts, vocab_size=1000, min_frequency=2, normalization="none") learns BPE merges.
- encode(text, add_bos=False, add_eos=False) runs the shared preprocessing pipeline and returns integer token IDs.
- resolve_token_id(token, vocabulary, unknown_policy='error') resolves a byte-token lookup; choose `unknown_policy='unk'` to receive UNK_ID for an out-of-vocabulary piece.
- decode(token_ids, skip_special_tokens=True) reconstructs text.
- save(path) and Tokenizer.load(path) persist and restore a complete tokenizer.
- vocab_size returns the actual number of IDs, including reserved special-token slots.

The requested vocabulary size is an upper bound: training stops early when no pair meets min_frequency.

## Special tokens

| ID | Token | Purpose |
|---:|---|---|
| 0 | <|pad|> | Batch padding (reserved; not automatically inserted) |
| 1 | <|bos|> | Beginning of sequence |
| 2 | <|eos|> | End of sequence |
| 3 | <|unk|> | Reserved unknown token |

BOS and EOS are inserted only when requested. Literal text that happens to look like a special-token spelling is encoded as ordinary UTF-8 bytes; it is not interpreted as control data.

## Normalization

- none preserves exact input code points (default).
- NFC applies canonical Unicode composition.
- NFKC applies compatibility normalization and can change text semantics.

Choose one policy for a model's entire training and inference lifecycle. The setting is persisted with the model.

## Tests

From the repository root:

    python -m unittest discover -s alvis/brain/tokenizer/tests -v

The suite covers BPE learning and determinism, all-byte coverage, Unicode round trips, special-token behavior, preprocessing preservation and validation, explicit OOV fallback, normalization persistence, invalid inputs, and corrupted model files.

## Current limitations and next design gates

- This is a correctness-first reference implementation; pure-Python BPE training is not optimized for very large corpora.
- There is no GPT-style regex pre-tokenizer, dropout, streaming encoder, batch API, or incremental streaming decoder yet.
- The tokenizer has not been trained on a large representative ALVIS corpus and is not ready to define a production model vocabulary.
- Do not change token IDs, normalization policy, or serialization format casually after model weights depend on them. Any incompatible change requires an explicit format/version migration.

## Acceptance checklist

- [x] The complete test suite passes in GitHub Actions on Python 3.11, 3.12, and 3.13. A local workstation run remains an additional check.
- [x] Training is deterministic for a fixed corpus and configuration.
- [x] Encode/decode round trips preserve text under the selected normalization policy.
- [x] Save/load preserves vocabulary, merges, and normalization exactly.
- [x] Corrupt model files fail with clear validation errors.
- [ ] The future Brain embedding layer consumes the same tokenizer IDs and vocabulary size (integration gate for the Embeddings subsystem).
