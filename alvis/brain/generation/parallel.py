"""Explicit parallel-inference strategy selection."""
from __future__ import annotations

from torch import nn
from .optimization import shard_model_across_devices, wrap_data_parallel


def create_parallel_inference_model(
    model: nn.Module,
    devices: list[str | int],
    *,
    strategy: str = "pipeline",
) -> nn.Module:
    """Create a pipeline-sharded or data-parallel inference copy.

    Pipeline placement assigns contiguous Transformer blocks to devices and
    transfers activations between them. Data parallelism replicates the full
    model and distributes independent batch rows; it requires multiple GPUs.
    """
    if not isinstance(model, nn.Module):
        raise TypeError("model must be a torch.nn.Module.")
    if not isinstance(devices, list) or len(devices) < 2:
        raise ValueError("devices must be a list containing at least two devices.")
    if strategy == "pipeline":
        return shard_model_across_devices(model, devices)
    if strategy == "data":
        if any(isinstance(device, bool) or not isinstance(device, int) for device in devices):
            raise TypeError("DataParallel devices must be CUDA device indices.")
        return wrap_data_parallel(model, devices)
    raise ValueError("strategy must be 'pipeline' or 'data'.")
