# ALVIS Training Pipeline

This package trains and fine-tunes the decoder-only model in
`alvis.brain.neural_network`. Implemented training software is not a pretrained
checkpoint and does not imply that the model has learned language.

## Data and batching

`CausalLanguageModelingDataset` converts a one-dimensional token-ID stream into
fixed-length examples. Encode text with the ALVIS tokenizer first. The dataset
does not download or scrape data and does not assume a dataset license.
`collate_language_modeling` right-pads variable-length examples and returns
`input_ids`, a boolean `attention_mask`, and `labels`. The model performs the
next-token shift and ignores padded target positions.

## Optimizer and training

`TrainingConfig` validates AdamW hyperparameters, batch size, gradient
accumulation, clipping, warmup, cosine decay, seed, and precision. The optimizer
excludes biases, vectors, and normalization parameters from weight decay.
`Trainer` supports CPU and CUDA, gradient accumulation, global gradient
clipping, finite-loss checks, evaluation, and state counters.

Precision options:
- `fp32`: full precision, default and portable.
- `bf16`: automatic mixed precision on supported CPU/CUDA hardware.
- `fp16`: CUDA-only automatic mixed precision with gradient scaling.

Use `device="cpu"` to force CPU. Use `precision="fp32"` for deterministic
compatibility testing. Mixed precision depends on hardware and PyTorch support;
it is not a promise of speedup on every device.

## Checkpoint and resume

`save_checkpoint` atomically writes model weights, optimizer and scheduler
state, AMP scaler state, Python/PyTorch RNG state, completed optimizer step,
and optional training counters/metadata. Supply the same optimizer, scheduler,
and scaler to `load_checkpoint` to resume. The returned metadata includes the
step and caller-supplied training state.

Only load checkpoint files from trusted sources: PyTorch checkpoint files use
Python serialization. Keep large datasets and checkpoints outside source control.

## Example

```python
from torch.utils.data import DataLoader
from alvis.brain.neural_network import ALVISTransformerLM, TransformerConfig
from alvis.brain.training import (
    TrainingConfig, CausalLanguageModelingDataset,
    collate_language_modeling, Trainer, save_checkpoint,
)

train_set = CausalLanguageModelingDataset(token_ids, sequence_length=256)
train_loader = DataLoader(train_set, batch_size=8, shuffle=True,
                          collate_fn=collate_language_modeling)
model = ALVISTransformerLM(TransformerConfig(vocab_size=tokenizer.vocab_size))
config = TrainingConfig(total_steps=1000, warmup_steps=50, precision="fp32")
trainer = Trainer(model, config)
for epoch in range(epochs):
    print(trainer.train_epoch(train_loader))
    print(trainer.evaluate(validation_loader))
    save_checkpoint("checkpoints/latest.pt", model, trainer.optimizer,
                    trainer.scheduler, trainer.state.step, config,
                    scaler=trainer.scaler,
                    training_state={"examples_seen": trainer.state.examples_seen})
```

## Acceptance criteria

- [x] Token-ID dataset and variable-length padding-aware collation.
- [x] Validated configuration, AdamW decay groups, warmup/cosine scheduler.
- [x] Gradient accumulation, clipping, finite-loss checks, and evaluation.
- [x] FP32 and optional BF16/FP16 mixed-precision execution paths.
- [x] Atomic versioned checkpoint with optimizer/scheduler/scaler/RNG state.
- [x] CPU tests and CI regression coverage.
- [ ] Actual model pretraining on a documented, licensed corpus (Layer 6).
- [ ] Distributed training, sharded/streaming datasets, and multi-node orchestration.

A complete training pipeline does not mean a trained general-purpose model exists.
That requires real data, compute, training runs, held-out validation, and evaluation.
