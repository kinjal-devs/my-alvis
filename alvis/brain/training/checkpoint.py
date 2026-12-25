"""Atomic, versioned training checkpoint persistence."""
from pathlib import Path
import os
import random
import tempfile
import torch

CHECKPOINT_VERSION = 1


def _rng_state():
    state = {"python": random.getstate(), "torch": torch.get_rng_state()}
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def save_checkpoint(path, model, optimizer=None, scheduler=None, step=0,
                    config=None, extra=None, scaler=None, training_state=None):
    """Save model, optimizer, scheduler, AMP scaler, and RNG state atomically."""
    if isinstance(step, bool) or not isinstance(step, int) or step < 0:
        raise ValueError("step must be a non-negative integer.")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "version": CHECKPOINT_VERSION, "model": model.state_dict(),
        "step": step, "config": config.to_dict() if hasattr(config, "to_dict") else config,
        "rng": _rng_state(), "extra": extra or {},
        "training_state": training_state or {},
    }
    if optimizer is not None:
        payload["optimizer"] = optimizer.state_dict()
    if scheduler is not None:
        payload["scheduler"] = scheduler.state_dict()
    if scaler is not None:
        payload["scaler"] = scaler.state_dict()
    fd, temporary = tempfile.mkstemp(prefix=path.name, suffix=".tmp", dir=path.parent)
    os.close(fd)
    try:
        torch.save(payload, temporary)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def load_checkpoint(path, model, optimizer=None, scheduler=None, map_location="cpu",
                    restore_rng=True, strict=True, scaler=None):
    """Restore training state from a trusted checkpoint and return its metadata."""
    try:
        payload = torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:  # PyTorch versions without weights_only
        payload = torch.load(path, map_location=map_location)
    if not isinstance(payload, dict) or payload.get("version") != CHECKPOINT_VERSION:
        raise ValueError("Unsupported or invalid ALVIS checkpoint.")
    if not isinstance(payload.get("step"), int) or payload["step"] < 0:
        raise ValueError("Checkpoint step is invalid.")
    model.load_state_dict(payload["model"], strict=strict)
    if optimizer is not None:
        if "optimizer" not in payload:
            raise ValueError("Checkpoint does not contain optimizer state.")
        optimizer.load_state_dict(payload["optimizer"])
    if scheduler is not None:
        if "scheduler" not in payload:
            raise ValueError("Checkpoint does not contain scheduler state.")
        scheduler.load_state_dict(payload["scheduler"])
    if scaler is not None:
        if "scaler" not in payload:
            raise ValueError("Checkpoint does not contain AMP scaler state.")
        scaler.load_state_dict(payload["scaler"])
    if restore_rng and "rng" in payload:
        random.setstate(payload["rng"]["python"])
        torch.set_rng_state(payload["rng"]["torch"].cpu())
        if torch.cuda.is_available() and "cuda" in payload["rng"]:
            torch.cuda.set_rng_state_all(payload["rng"]["cuda"])
    return {"step": payload["step"], "config": payload.get("config"),
            "extra": payload.get("extra", {}),
            "training_state": payload.get("training_state", {})}
