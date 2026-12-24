"""Validated training configuration."""
from dataclasses import asdict, dataclass
import math


@dataclass
class TrainingConfig:
    learning_rate: float = 3e-4
    weight_decay: float = 0.1
    betas: tuple[float, float] = (0.9, 0.95)
    eps: float = 1e-8
    batch_size: int = 8
    gradient_accumulation_steps: int = 1
    max_grad_norm: float = 1.0
    warmup_steps: int = 0
    total_steps: int = 1000
    min_learning_rate_ratio: float = 0.1
    seed: int = 42

    def __post_init__(self):
        for name in ("batch_size", "gradient_accumulation_steps", "total_steps"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer.")
        if isinstance(self.warmup_steps, bool) or not isinstance(self.warmup_steps, int) or self.warmup_steps < 0:
            raise ValueError("warmup_steps must be a non-negative integer.")
        if self.warmup_steps >= self.total_steps:
            raise ValueError("warmup_steps must be smaller than total_steps.")
        for name in ("learning_rate", "eps", "max_grad_norm"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive.")
        if isinstance(self.weight_decay, bool) or not isinstance(self.weight_decay, (int, float)) or not math.isfinite(self.weight_decay) or self.weight_decay < 0:
            raise ValueError("weight_decay must be finite and non-negative.")
        if (len(self.betas) != 2 or any(isinstance(x, bool) or not isinstance(x, (int, float)) or not 0 <= x < 1 for x in self.betas)):
            raise ValueError("betas must contain two values in [0, 1).")
        if not 0 < self.min_learning_rate_ratio <= 1:
            raise ValueError("min_learning_rate_ratio must be in (0, 1].")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int):
            raise ValueError("seed must be an integer.")

    def to_dict(self):
        result = asdict(self)
        result["betas"] = list(self.betas)
        return result
