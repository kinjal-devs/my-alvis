"""Supervised fine-tuning orchestration and validation checkpoint selection."""
from __future__ import annotations

import math
from ..training import save_checkpoint


def run_supervised_finetuning(trainer, train_loader, validation_loader, epochs, checkpoint_path):
    """Run SFT epochs and retain the checkpoint with the lowest validation loss."""
    if isinstance(epochs, bool) or not isinstance(epochs, int) or epochs <= 0:
        raise ValueError("epochs must be a positive integer.")
    history, best_loss, best_epoch = [], math.inf, None
    for epoch in range(1, epochs + 1):
        train_metrics = trainer.train_epoch(train_loader)
        validation_metrics = trainer.evaluate(validation_loader)
        validation_loss = validation_metrics["loss"]
        if not math.isfinite(validation_loss):
            raise FloatingPointError("SFT validation loss is non-finite.")
        history.append({"epoch": epoch, "train": train_metrics, "validation": validation_metrics})
        if validation_loss < best_loss:
            best_loss, best_epoch = validation_loss, epoch
            save_checkpoint(
                checkpoint_path, trainer.model, trainer.optimizer, trainer.scheduler,
                trainer.state.step, trainer.config,
                extra={"epoch": epoch, "best_validation_loss": best_loss},
                scaler=trainer.scaler,
                training_state={"epoch": epoch, "examples_seen": trainer.state.examples_seen,
                                "best_validation_loss": best_loss},
            )
    return {"history": history, "best_epoch": best_epoch,
            "best_validation_loss": best_loss, "checkpoint_path": str(checkpoint_path)}
