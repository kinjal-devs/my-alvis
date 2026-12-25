"""Small, explicit helpers around PyTorch's automatic differentiation engine."""
from __future__ import annotations

from collections.abc import Iterable
import math

import torch
from torch import Tensor, nn


def backward(loss: Tensor, gradient: Tensor | None = None, *,
             retain_graph: bool = False) -> None:
    """Run reverse-mode autodiff after validating the loss and optional seed."""
    if not isinstance(loss, Tensor) or not loss.is_floating_point():
        raise TypeError("loss must be a floating-point tensor.")
    if not loss.requires_grad:
        raise ValueError("loss does not require gradients.")
    if not torch.isfinite(loss).all():
        raise FloatingPointError("loss contains non-finite values.")
    if gradient is None and loss.ndim != 0:
        raise ValueError("A non-scalar loss requires an explicit gradient tensor.")
    if gradient is not None:
        if gradient.shape != loss.shape:
            raise ValueError("gradient must have the same shape as loss.")
        if gradient.device != loss.device or gradient.dtype != loss.dtype:
            raise ValueError("gradient must match loss device and dtype.")
        if not torch.isfinite(gradient).all():
            raise FloatingPointError("gradient contains non-finite values.")
    loss.backward(gradient=gradient, retain_graph=retain_graph)


def _parameters(source: nn.Module | Iterable[nn.Parameter]):
    values = source.parameters() if isinstance(source, nn.Module) else source
    seen: set[int] = set()
    for parameter in values:
        if not isinstance(parameter, nn.Parameter):
            raise TypeError("Expected a module or an iterable of torch.nn.Parameter objects.")
        if id(parameter) not in seen:
            seen.add(id(parameter))
            yield parameter


def zero_grad(source: nn.Module | Iterable[nn.Parameter], *,
              set_to_none: bool = True) -> None:
    """Clear gradients, including parameters shared by tied weights only once."""
    if not isinstance(set_to_none, bool):
        raise TypeError("set_to_none must be a boolean.")
    for parameter in _parameters(source):
        if set_to_none:
            parameter.grad = None
        elif parameter.grad is not None:
            parameter.grad.zero_()


def gradients_are_finite(source: nn.Module | Iterable[nn.Parameter]) -> bool:
    """Return False if any existing parameter gradient contains NaN or infinity."""
    return all(parameter.grad is None or bool(torch.isfinite(parameter.grad).all())
               for parameter in _parameters(source))


def clip_grad_norm_(source: nn.Module | Iterable[nn.Parameter],
                    max_norm: float, *, error_if_nonfinite: bool = True) -> Tensor:
    """Clip the global norm of existing gradients and return the pre-clip norm."""
    if (isinstance(max_norm, bool) or not isinstance(max_norm, (int, float))
            or not math.isfinite(max_norm) or max_norm <= 0):
        raise ValueError("max_norm must be a positive number.")
    if not isinstance(error_if_nonfinite, bool):
        raise TypeError("error_if_nonfinite must be a boolean.")
    parameters = [p for p in _parameters(source) if p.grad is not None]
    if not parameters:
        return torch.tensor(0.0)
    return torch.nn.utils.clip_grad_norm_(
        parameters, float(max_norm), error_if_nonfinite=error_if_nonfinite
    )
