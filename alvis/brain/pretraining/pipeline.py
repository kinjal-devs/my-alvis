"""End-to-end preparation and validation-driven pretraining orchestration."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import math

from .corpus import load_jsonl_corpus, filter_and_deduplicate, split_documents, mix_corpora
from .dataset import tokenize_documents, write_tokenized_jsonl
from ..training import save_checkpoint


@dataclass
class PretrainingConfig:
    min_chars: int = 20
    max_chars: int | None = 1_000_000
    normalization: str = "NFC"
    validation_fraction: float = 0.02
    seed: int = 42
    sequence_length: int = 512
    stride: int | None = None

    def __post_init__(self):
        if isinstance(self.sequence_length, bool) or not isinstance(self.sequence_length, int) or self.sequence_length < 2:
            raise ValueError("sequence_length must be an integer >= 2.")
        if self.stride is not None and (
            isinstance(self.stride, bool) or not isinstance(self.stride, int) or self.stride < 1
        ):
            raise ValueError("stride must be a positive integer or None.")
        if self.normalization not in {"none", "NFC", "NFKC"}:
            raise ValueError("Unsupported normalization mode.")


def prepare_pretraining_corpus(
    source_paths,
    tokenizer,
    output_dir: str | Path,
    config: PretrainingConfig | None = None,
    source_weights: dict[str, float] | None = None,
):
    """Filter/deduplicate, optionally mix source groups, split, tokenize, and persist."""
    config = config or PretrainingConfig()
    documents = load_jsonl_corpus(source_paths)
    cleaned, report = filter_and_deduplicate(
        documents, config.min_chars, config.max_chars, config.normalization
    )
    if source_weights:
        grouped = {}
        for document in cleaned:
            grouped.setdefault(document.source, []).append(document)
        if set(grouped) != set(source_weights):
            raise ValueError("source_weights must match the source labels present in the corpus.")
        cleaned = mix_corpora(grouped, source_weights, config.seed)
    train_docs, validation_docs = split_documents(
        cleaned, config.validation_fraction, config.seed
    )
    train_rows = tokenize_documents(train_docs, tokenizer)
    validation_rows = tokenize_documents(validation_docs, tokenizer)
    output_dir = Path(output_dir)
    train_count = write_tokenized_jsonl(output_dir / "train.jsonl", train_rows)
    validation_count = write_tokenized_jsonl(output_dir / "validation.jsonl", validation_rows)
    return {
        "report": report,
        "train_documents": train_count,
        "validation_documents": validation_count,
        "train_path": str(output_dir / "train.jsonl"),
        "validation_path": str(output_dir / "validation.jsonl"),
        "tokenizer_vocab_size": tokenizer.vocab_size,
        "sequence_length": config.sequence_length,
        "stride": config.stride or config.sequence_length,
    }


def run_pretraining(trainer, train_loader, validation_loader, epochs: int, checkpoint_path):
    """Train epochs and keep only the checkpoint with the lowest validation loss."""
    if isinstance(epochs, bool) or not isinstance(epochs, int) or epochs <= 0:
        raise ValueError("epochs must be a positive integer.")
    history = []
    best_validation_loss = math.inf
    best_epoch = None
    for epoch in range(1, epochs + 1):
        train_metrics = trainer.train_epoch(train_loader)
        validation_metrics = trainer.evaluate(validation_loader)
        validation_loss = validation_metrics["loss"]
        if not math.isfinite(validation_loss):
            raise FloatingPointError("Validation loss is non-finite; refusing checkpoint selection.")
        history.append({
            "epoch": epoch,
            "train": train_metrics,
            "validation": validation_metrics,
        })
        if validation_loss < best_validation_loss:
            best_validation_loss = validation_loss
            best_epoch = epoch
            save_checkpoint(
                checkpoint_path, trainer.model, trainer.optimizer, trainer.scheduler,
                trainer.state.step, trainer.config,
                extra={"epoch": epoch, "best_validation_loss": best_validation_loss},
                scaler=trainer.scaler,
                training_state={"epoch": epoch, "examples_seen": trainer.state.examples_seen,
                                "best_validation_loss": best_validation_loss},
            )
    return {
        "history": history,
        "best_epoch": best_epoch,
        "best_validation_loss": best_validation_loss,
        "checkpoint_path": str(checkpoint_path),
    }
