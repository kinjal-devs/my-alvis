# ALVIS Pretraining Pipeline

This package prepares a documented corpus and executes causal next-token
pretraining with the Layer 5 trainer. It does not download data or select
datasets on the user's behalf. Supply UTF-8 JSONL files containing objects
with a string `text` field; optional `source` and object `metadata` fields
are retained.

## Pipeline

1. **Corpus preparation:** load JSONL documents and validate their schema.
2. **Filtering:** normalize Unicode and whitespace; reject empty, too-short,
   or too-long records.
3. **Deduplication:** remove exact duplicates after normalization before
   splitting, preventing identical records from leaking across train/validation.
4. **Data mixing:** optionally sample source groups without replacement using
   deterministic source weights and a seed.
5. **Train/validation split:** deterministic document-level split before
   tokenization.
6. **Tokenization:** use the exact ALVIS tokenizer and add explicit BOS/EOS IDs.
7. **Tokenized datasets:** atomically persist train and validation JSONL files.
8. **Training:** use the Layer 5 causal language model trainer; labels are
   shifted by the model for next-token prediction.
9. **Validation and selection:** evaluate each epoch and save the checkpoint
   with the lowest validation loss.

## Input example

```json
{"text":"A permitted training document.","source":"licensed-source-a","metadata":{"license":"CC-BY-4.0"}}
{"text":"Another permitted document.","source":"licensed-source-b","metadata":{"license":"CC0-1.0"}}
```

Keep license and provenance details in metadata. Verify that every source's
license permits the intended training use. This pipeline does not make legal
determinations, fetch external corpora, or remove personally identifying data
automatically.

## API

```python
from alvis.brain.pretraining import (
    PretrainingConfig, prepare_pretraining_corpus, load_tokenized_stream,
)
from alvis.brain.training import CausalLanguageModelingDataset

result = prepare_pretraining_corpus(
    ["data/source-a.jsonl", "data/source-b.jsonl"],
    tokenizer,
    "artifacts/pretraining",
    PretrainingConfig(validation_fraction=0.02, sequence_length=512),
)
train_ids = load_tokenized_stream(result["train_path"])
train_dataset = CausalLanguageModelingDataset(train_ids, 512)
```

For multiple source labels, pass `source_weights={"source-a": 2.0,
"source-b": 1.0}`. Mixing is deterministic for a fixed seed and samples
without replacement. All documents are retained unless a maximum is requested
through the lower-level `mix_corpora` API.

`run_pretraining(trainer, train_loader, validation_loader, epochs,
checkpoint_path)` runs training and validation and keeps the checkpoint with
the lowest validation loss. The checkpoint stores optimizer, scheduler, AMP
scaler, RNG, epoch, and example counters for resumption.

## Limitations and training status

- Corpus preparation currently loads documents and tokenized streams into
  memory; it is a reference pipeline, not a web-scale streaming/sharded loader.
- Filtering/deduplication is exact normalized-text deduplication, not semantic
  near-duplicate detection.
- No corpus is bundled and no pretraining run is claimed by this implementation.
- A real pretrained model requires appropriately licensed representative data,
  sufficient compute, completed training, held-out loss/perplexity reports,
  checkpoint selection, and downstream evaluation.

## Acceptance criteria

- [x] Corpus schema validation and preparation.
- [x] Configurable length filtering and Unicode normalization.
- [x] Exact deduplication before split.
- [x] Deterministic weighted data mixing.
- [x] Document-level train/validation split.
- [x] Tokenized train/validation dataset creation with the ALVIS tokenizer.
- [x] Causal next-token training through the Layer 5 model/trainer.
- [x] Validation loss and best-checkpoint selection.
- [x] Unit tests and API documentation.
- [ ] Large-scale streaming/sharded corpus processing and an actual trained checkpoint.
