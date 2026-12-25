"""Safe, versioned, atomic model-weight serialization."""
from __future__ import annotations

import os
import pickle
from pathlib import Path
import tempfile
from typing import Any

import torch
from torch import nn

WEIGHTS_FORMAT_VERSION = 1


def _safe_metadata(value: Any) -> bool:
    if value is None or isinstance(value, (str, bool, int, float, torch.Tensor)):
        return True
    if isinstance(value, (list, tuple)):
        return all(_safe_metadata(item) for item in value)
    if isinstance(value, dict):
        return all(isinstance(key, str) and _safe_metadata(item)
                   for key, item in value.items())
    return False


def save_weights(path: str | os.PathLike[str], model: nn.Module, *,
                 metadata: dict[str, Any] | None = None) -> None:
    """Atomically save a model state_dict and primitive/tensor metadata.

    The file contains weights only—not optimizer state or Python model objects.
    Loading uses PyTorch's restricted weights-only unpickler.
    """
    if not isinstance(model, nn.Module):
        raise TypeError("model must be a torch.nn.Module.")
    if metadata is not None and not isinstance(metadata, dict):
        raise TypeError("metadata must be a dictionary.")
    if metadata is not None and not _safe_metadata(metadata):
        raise TypeError("metadata may contain only strings, numbers, booleans, None, tensors, and nested lists/tuples/dictionaries with string keys.")
    state = {name: tensor.detach().cpu().clone()
             for name, tensor in model.state_dict().items()}
    payload = {
        "format_version": WEIGHTS_FORMAT_VERSION,
        "state_dict": state,
        "metadata": metadata or {},
    }
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(
        prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent
    )
    os.close(descriptor)
    try:
        torch.save(payload, temporary)
        os.replace(temporary, destination)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def load_weights(path: str | os.PathLike[str], model: nn.Module, *,
                 map_location: str | torch.device = "cpu",
                 strict: bool = True) -> dict[str, Any]:
    """Load validated weights into an existing model and return metadata."""
    if not isinstance(model, nn.Module):
        raise TypeError("model must be a torch.nn.Module.")
    if not isinstance(strict, bool):
        raise TypeError("strict must be a boolean.")
    try:
        payload = torch.load(path, map_location=map_location, weights_only=True)
    except (OSError, RuntimeError, EOFError, pickle.UnpicklingError) as exc:
        raise ValueError(f"Could not read model weights: {exc}") from exc
    if not isinstance(payload, dict) or payload.get("format_version") != WEIGHTS_FORMAT_VERSION:
        raise ValueError("Unsupported or invalid model-weight file.")
    state = payload.get("state_dict")
    metadata = payload.get("metadata", {})
    if not isinstance(state, dict) or not isinstance(metadata, dict):
        raise ValueError("Model-weight file has invalid state_dict or metadata.")
    if any(not isinstance(name, str) or not isinstance(value, torch.Tensor)
           for name, value in state.items()):
        raise ValueError("state_dict must map string names to tensors.")
    model.load_state_dict(state, strict=strict)
    return metadata
