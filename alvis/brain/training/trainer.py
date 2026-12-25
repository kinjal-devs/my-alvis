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
    """Trainer with accumulation, clipping, AMP, evaluation, and resume state."""

    def __init__(self, model, config: TrainingConfig, device=None, optimizer=None, scheduler=None):
        self.model = model
        self.config = config
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        if config.precision == "fp16" and self.device.type != "cuda":
            raise ValueError("fp16 mixed precision requires a CUDA device; use bf16 or fp32 on CPU.")
        if config.precision == "bf16" and self.device.type not in {"cuda", "cpu"}:
            raise ValueError("bf16 mixed precision is supported only on CPU or CUDA.")
        self.model.to(self.device)
        self.optimizer = optimizer or build_optimizer(model, config)
        self.scheduler = scheduler or build_scheduler(self.optimizer, config)
        self.scaler = torch.cuda.amp.GradScaler(enabled=(self.device.type == "cuda" and config.precision == "fp16"))
        self.state = TrainingState()
        self._autocast_dtype = {"fp32": None, "bf16": torch.bfloat16, "fp16": torch.float16}[config.precision]
        random.seed(config.seed)
        torch.manual_seed(config.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(config.seed)

    def _autocast(self):
        return torch.autocast(
            device_type=self.device.type,
            dtype=self._autocast_dtype or torch.float32,
            enabled=self._autocast_dtype is not None,
        )

    def _batch(self, batch):
        if not isinstance(batch, dict) or "input_ids" not in batch:
            raise ValueError("Each batch must contain input_ids.")
        return {k: v.to(self.device) if isinstance(v, torch.Tensor) else v
                for k, v in batch.items()}

    def train_epoch(self, dataloader):
        self.model.train()
        total_loss, total_tokens, pending, batches = 0.0, 0, 0, 0
        self.optimizer.zero_grad(set_to_none=True)
        for batch in dataloader:
            batch = self._batch(batch)
            with self._autocast():
                output = self.model(**batch)
                loss = output.get("loss")
            if loss is None or not torch.isfinite(loss):
                raise FloatingPointError("Training produced a missing or non-finite loss.")
            self.scaler.scale(loss / self.config.gradient_accumulation_steps).backward()
            pending += 1
            batches += 1
            mask = batch.get("attention_mask")
            total_tokens += int(mask.sum().item()) if mask is not None else int(batch["input_ids"].numel())
            total_loss += float(loss.detach().float().item())
            if pending == self.config.gradient_accumulation_steps:
                self._optimizer_step()
                pending = 0
            self.state.examples_seen += batch["input_ids"].shape[0]
        if pending:
            correction = self.config.gradient_accumulation_steps / pending
            for parameter in self.model.parameters():
                if parameter.grad is not None:
                    parameter.grad.mul_(correction)
            self._optimizer_step()
        if total_tokens == 0 or batches == 0:
            raise ValueError("Training dataloader yielded no tokens.")
        mean_loss = total_loss / batches
        return {"loss": mean_loss, "tokens": total_tokens,
                "perplexity": math.exp(min(20.0, mean_loss))}

    def _optimizer_step(self):
        self.scaler.unscale_(self.optimizer)
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.max_grad_norm)
        self.scaler.step(self.optimizer)
        self.scaler.update()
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
                with self._autocast():
                    output = self.model(**batch)
                    loss = output.get("loss")
                if loss is None or not torch.isfinite(loss):
                    raise FloatingPointError("Evaluation produced a missing or non-finite loss.")
                total_loss += float(loss.float().item())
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
