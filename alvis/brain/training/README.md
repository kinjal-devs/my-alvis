# ALVIS Training and Fine-tuning

This package trains and fine-tunes the decoder-only model in
`alvis.brain.neural_network`. It is a training implementation, not a pretrained
checkpoint or a claim that ALVIS has learned language.

## Data

`CausalLanguageModelingDataset` converts a one-dimensional token-ID stream into
fixed-length examples. Use the ALVIS tokenizer to encode text first. The dataset
does not download data, silently scrape sources, or assume a dataset license.
Choose training and validation corpora whose licenses and provenance permit use.

`collate_language_modeling` right-pads variable-length examples and returns
`input_ids`, boolean `attention_mask`, and `labels`. The model shifts labels
internally so each position predicts the next token; padding targets are ignored.

```python
from torch.utils.data import DataLoader
from alvis.brain.training import CausalLanguageModelingDataset, collate_language_modeling

train_data = CausalLanguageModelingDataset(token_ids, sequence_length=256, stride=256)
train_loader = DataLoader(
    train_data, batch_size=8, shuffle=True,
    collate_fn=collate_language_modeling,
)
```

## Training

`TrainingConfig` validates AdamW, batch size, gradient accumulation, clipping,
warmup, cosine decay, and deterministic seed settings. Weight decay is excluded
from biases, vectors, and normalization parameters. The `Trainer` supports CPU
and automatically selects CUDA when available; pass `device="cpu"` to force CPU.

```python
from alvis.brain.neural_network import ALVISTransformerLM, TransformerConfig
from alvis.brain.training import TrainingConfig, Trainer

model = ALVISTransformerLM(TransformerConfig(vocab_size=tokenizer.vocab_size))
config = TrainingConfig(total_steps=1000, warmup_steps=50)
trainer = Trainer(model, config)
for epoch in range(epochs):
    print(trainer.train_epoch(train_loader))
    print(trainer.evaluate(validation_loader))
```

The trainer performs gradient accumulation, global gradient clipping, optimizer
and scheduler steps, finite-loss checks, evaluation without gradients, and restores
the model's previous train/eval mode after evaluation. It reports mean batch loss,
token count, and perplexity. For large or production corpora, build a streaming
dataset rather than materializing the entire token stream in memory.

## Checkpoints and resume

`save_checkpoint` writes a versioned checkpoint through an atomic file replacement.
It includes model weights, completed optimizer step, Python/PyTorch RNG state,
optional optimizer and scheduler state, configuration metadata, and caller metadata.
`load_checkpoint` restores those states and returns the saved step/config/metadata.
Pass the optimizer and scheduler to resume training rather than only loading weights.

```python
from alvis.brain.training import save_checkpoint, load_checkpoint

save_checkpoint("checkpoints/latest.pt", model, trainer.optimizer,
                trainer.scheduler, trainer.state.step, config)
metadata = load_checkpoint("checkpoints/latest.pt", model, trainer.optimizer,
                           trainer.scheduler)
trainer.state.step = metadata["step"]
```

Only load checkpoints from trusted sources: PyTorch checkpoint files can contain
Python serialization data. Keep checkpoints and datasets outside source control
unless there is a deliberate, safe reason to version them.

## Scope and acceptance criteria

- [x] Token-ID dataset and variable-length padding-aware collation.
- [x] Validated training configuration and decoupled AdamW weight decay.
- [x] Warmup plus cosine learning-rate schedule.
- [x] Gradient accumulation, clipping, finite-loss checks and evaluation.
- [x] Atomic versioned checkpoints with optimizer/scheduler/RNG resume state.
- [x] CPU-compatible tests and CI coverage.
- [ ] A real ALVIS checkpoint trained on a documented, licensed corpus.
- [ ] Large-scale distributed training, streaming/sharded datasets, and mixed precision.

The final three items are deliberately not claimed as implemented. Training code
can be complete while model weights remain randomly initialized.
