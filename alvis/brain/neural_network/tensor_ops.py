"""Validated tensor primitives used by the neural-network stack.

These operations are thin, differentiable PyTorch building blocks. They keep
shape/device/dtype errors explicit while delegating kernels and gradients to
PyTorch's tensor and autograd implementations.
"""
from __future__ import annotations

import torch
from torch import Tensor
from torch.nn import functional as F


def _require_float_tensor(value: Tensor, name: str = "input") -> None:
    if not isinstance(value, Tensor):
        raise TypeError(f"{name} must be a torch.Tensor.")
    if not value.is_floating_point():
        raise TypeError(f"{name} must have a floating-point dtype.")
    if value.numel() == 0:
        raise ValueError(f"{name} must not be empty.")


def matmul(left: Tensor, right: Tensor) -> Tensor:
    """Differentiable matrix multiplication with explicit compatibility checks."""
    _require_float_tensor(left, "left")
    _require_float_tensor(right, "right")
    if left.device != right.device:
        raise ValueError("left and right must be on the same device.")
    if left.dtype != right.dtype:
        raise TypeError("left and right must have the same dtype.")
    if left.ndim < 1 or right.ndim < 1:
        raise ValueError("matmul operands must have at least one dimension.")
    if left.shape[-1] != (right.shape[-2] if right.ndim >= 2 else right.shape[0]):
        raise ValueError("matmul inner dimensions do not match.")
    return torch.matmul(left, right)


def activation(name: str, value: Tensor) -> Tensor:
    """Apply a named elementwise activation: gelu, relu, silu, or tanh."""
    _require_float_tensor(value)
    if not isinstance(name, str):
        raise TypeError("activation name must be a string.")
    functions = {
        "gelu": F.gelu,
        "relu": F.relu,
        "silu": F.silu,
        "swish": F.silu,
        "tanh": torch.tanh,
    }
    key = name.lower()
    if key not in functions:
        raise ValueError(f"Unsupported activation {name!r}; choose from gelu, relu, silu, tanh.")
    return functions[key](value)


def softmax(value: Tensor, dim: int = -1) -> Tensor:
    """Numerically stable softmax; half-precision inputs accumulate in float32.

    Negative infinity is accepted for masked entries, but every reduction
    slice must contain at least one finite value. NaN and positive infinity
    are rejected rather than silently producing invalid probabilities.
    """
    _require_float_tensor(value)
    if isinstance(dim, bool) or not isinstance(dim, int):
        raise TypeError("dim must be an integer.")
    if dim < -value.ndim or dim >= value.ndim:
        raise ValueError("dim is out of range for the input rank.")
    if torch.isnan(value).any() or torch.isposinf(value).any():
        raise ValueError("softmax input cannot contain NaN or positive infinity.")
    if not torch.isfinite(value).any(dim=dim).all():
        raise ValueError("Every softmax slice must contain at least one finite value.")
    compute_dtype = torch.float32 if value.dtype in (torch.float16, torch.bfloat16) else value.dtype
    return torch.softmax(value.to(compute_dtype), dim=dim).to(value.dtype)
