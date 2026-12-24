"""Device-agnostic training and evaluation orchestration."""
from dataclasses import dataclass
import math
import random
import torch
from torch import nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from .config import TrainingConfig


@dataclass
class TrainingState:
    step: int = 0
    examples_seen: int = 0


def build_optimizer(model: nn.Module, config: TrainingConfig):
    """AdamW with decay excluded from biases and normalization parameters."""
    decay, no_decay = [], []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        if parameter.ndim < 2 or name.endswith(".bias") or "norm" in name.lower():
            no_decay.append(parameter)
        else:
            decay.append(parameter)
    groups = []
    if decay:
        groups.append({"params": decay, "weight_decay": config.weight_decay})
    if no_decay:
        groups.append({"params": no_decay, "weight_decay": 0.0})
    if not groups:
        raise ValueError("Model has no trainable parameters.")
    return AdamW(groups, lr=config.learning_rate, betas=config.betas, eps=config.eps)


def build_scheduler(optimizer, config: TrainingConfig):
    """Linear warmup followed by cosine decay to a configurable LR floor."""
    def scale(step):
        if config.warmup_steps and step < config.warmup_steps:
            return float(step + 1) / config.warmup_steps
        progress = (step - config.warmup_steps) / max(1, config.total_steps - config.warmup_steps)
        progress = min(1.0, max(0.0, progress))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return config.min_learning_rate_ratio + (1 - config.min_learning_rate_ratio) * cosine
    return LambdaLR(optimizer, scale)


class Trainer:
    """Small, explicit trainer; expects batches from collate_language_modeling."""
    def __init__(self, model, config: TrainingConfig, device=None, optimizer=None, scheduler=None):
        self.model = model
        self.config = config
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model.to(self.device)
        self.optimizer = optimizer or build_optimizer(model, config)
        self.scheduler = scheduler or build_scheduler(self.optimizer, config)
        self.state = TrainingState()
        random.seed(config.seed)
        torch.manual_seed(config.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(config.seed)

    def _batch(self, batch):
        if not isinstance(batch, dict) or "input_ids" not in batch:
            raise ValueError("Each batch must contain input_ids.")
        return {k: v.to(self.device) if isinstance(v, torch.Tensor) else v
                for k, v in batch.items()}

    def train_epoch(self, dataloader):
        self.model.train()
        total_loss, total_tokens, pending = 0.0, 0, 0
        self.optimizer.zero_grad(set_to_none=True)
        for batch in dataloader:
            batch = self._batch(batch)
            output = self.model(**batch)
            loss = output.get("loss")
            if loss is None or not torch.isfinite(loss):
                raise FloatingPointError("Training produced a missing or non-finite loss.")
            (loss / self.config.gradient_accumulation_steps).backward()
            pending += 1
            mask = batch.get("attention_mask")
            total_tokens += int(mask.sum().item()) if mask is not None else int(batch["input_ids"].numel())
            total_loss += float(loss.detach().item())
            if pending == self.config.gradient_accumulation_steps:
                self._optimizer_step()
                pending = 0
            self.state.examples_seen += batch["input_ids"].shape[0]
        if pending:
            # Correct the final partial accumulation group.
            correction = self.config.gradient_accumulation_steps / pending
            for parameter in self.model.parameters():
                if parameter.grad is not None:
                    parameter.grad.mul_(correction)
            self._optimizer_step()
        if total_tokens == 0:
            raise ValueError("Training dataloader yielded no tokens.")
        return {"loss": total_loss / max(1, len(dataloader)), "tokens": total_tokens,
                "perplexity": math.exp(min(20.0, total_loss / max(1, len(dataloader))))}

    def _optimizer_step(self):
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.max_grad_norm)
        self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)
        self.scheduler.step()
        self.state.step += 1

    @torch.no_grad()
    def evaluate(self, dataloader):
        was_training = self.model.training
        self.model.eval()
        total_loss, batches, tokens = 0.0, 0, 0
        try:
            for batch in dataloader:
                batch = self._batch(batch)
                output = self.model(**batch)
                loss = output.get("loss")
                if loss is None or not torch.isfinite(loss):
                    raise FloatingPointError("Evaluation produced a missing or non-finite loss.")
                total_loss += float(loss.item())
                batches += 1
                mask = batch.get("attention_mask")
                tokens += int(mask[:, 1:].sum().item()) if mask is not None else int(batch["input_ids"].numel())
        finally:
            self.model.train(was_training)
        if not batches or not tokens:
            raise ValueError("Evaluation dataloader yielded no target tokens.")
        mean_loss = total_loss / batches
        return {"loss": mean_loss, "tokens": tokens,
                "perplexity": math.exp(min(20.0, mean_loss))}
