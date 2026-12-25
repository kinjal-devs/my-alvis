"""Parameter inspection and lifecycle helpers for PyTorch modules."""
from __future__ import annotations

from torch import nn


def named_parameters(module: nn.Module, *, trainable_only: bool = False):
    """Iterate unique named parameters; tied weights appear once."""
    if not isinstance(module, nn.Module):
        raise TypeError("module must be a torch.nn.Module.")
    if not isinstance(trainable_only, bool):
        raise TypeError("trainable_only must be a boolean.")
    return ((name, parameter) for name, parameter in module.named_parameters()
            if not trainable_only or parameter.requires_grad)


def parameter_count(module: nn.Module, *, trainable_only: bool = False) -> int:
    """Count unique scalar parameters, avoiding double-counting tied weights."""
    return sum(parameter.numel()
               for _, parameter in named_parameters(module, trainable_only=trainable_only))


def trainable_parameters(module: nn.Module):
    """Return an iterator over parameters currently marked trainable."""
    return (parameter for _, parameter in named_parameters(module, trainable_only=True))


def freeze(module: nn.Module) -> nn.Module:
    """Disable gradient tracking for every unique parameter in a module."""
    if not isinstance(module, nn.Module):
        raise TypeError("module must be a torch.nn.Module.")
    module.requires_grad_(False)
    return module


def unfreeze(module: nn.Module) -> nn.Module:
    """Enable gradient tracking for every unique parameter in a module."""
    if not isinstance(module, nn.Module):
        raise TypeError("module must be a torch.nn.Module.")
    module.requires_grad_(True)
    return module
