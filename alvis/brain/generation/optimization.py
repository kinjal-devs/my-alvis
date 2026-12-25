"""Generation optimization primitives.

These utilities are deliberately explicit about their scope: they provide
cache storage, dynamic weight-only quantization, request scheduling, memory
snapshots, and timing measurements. Model-integrated decoding and distributed
execution are exposed only where their correctness can be guaranteed.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import time
from typing import Any, Iterable

import torch
from torch import nn


class KVCache:
    """Per-layer append-only key/value cache for autoregressive decoding.

    Tensors use (batch, heads, sequence, head_dim). The cache is inference-only;
    cached tensors are detached and never retain an autograd graph.
    """
    def __init__(self, num_layers: int) -> None:
        if isinstance(num_layers, bool) or not isinstance(num_layers, int) or num_layers <= 0:
            raise ValueError("num_layers must be a positive integer.")
        self.num_layers = num_layers
        self._keys: list[torch.Tensor | None] = [None] * num_layers
        self._values: list[torch.Tensor | None] = [None] * num_layers

    @property
    def sequence_length(self) -> int:
        lengths = [x.shape[-2] for x in self._keys if x is not None]
        return lengths[0] if lengths else 0

    def update(self, layer: int, key: torch.Tensor, value: torch.Tensor
               ) -> tuple[torch.Tensor, torch.Tensor]:
        if isinstance(layer, bool) or not isinstance(layer, int) or not 0 <= layer < self.num_layers:
            raise IndexError("layer index is outside this cache.")
        if key.ndim != 4 or value.shape != key.shape:
            raise ValueError("key and value must have identical (batch, heads, seq, head_dim) shapes.")
        if not key.is_floating_point() or not value.is_floating_point():
            raise TypeError("key and value must be floating-point tensors.")
        if key.device != value.device or key.dtype != value.dtype:
            raise ValueError("key and value must share device and dtype.")
        previous = self._keys[layer]
        if previous is not None:
            if previous.shape[:2] != key.shape[:2] or previous.shape[-1] != key.shape[-1]:
                raise ValueError("new key shape is incompatible with the cached key.")
            if previous.device != key.device or previous.dtype != key.dtype:
                raise ValueError("new key device/dtype differs from the cache.")
            key = torch.cat((previous, key.detach()), dim=-2)
            value = torch.cat((self._values[layer], value.detach()), dim=-2)
        else:
            key, value = key.detach(), value.detach()
        self._keys[layer], self._values[layer] = key, value
        return key, value

    def get(self, layer: int) -> tuple[torch.Tensor, torch.Tensor] | None:
        if not 0 <= layer < self.num_layers:
            raise IndexError("layer index is outside this cache.")
        key, value = self._keys[layer], self._values[layer]
        return None if key is None else (key, value)

    def reset(self) -> None:
        self._keys = [None] * self.num_layers
        self._values = [None] * self.num_layers

    def reorder(self, indices: torch.Tensor) -> None:
        """Reorder batch rows, e.g. after beam/request selection."""
        if indices.ndim != 1 or indices.dtype not in (torch.int32, torch.int64):
            raise ValueError("indices must be a one-dimensional integer tensor.")
        self._keys = [None if x is None else x.index_select(0, indices.to(x.device)) for x in self._keys]
        self._values = [None if x is None else x.index_select(0, indices.to(x.device)) for x in self._values]


@dataclass
class GenerationRequest:
    """A queued generation request with an opaque caller-owned payload."""
    request_id: str
    payload: Any = None
    submitted_at: float = field(default_factory=time.monotonic)


class ContinuousBatchScheduler:
    """Bounded FIFO request scheduler; model execution remains caller-owned."""
    def __init__(self, max_batch_size: int) -> None:
        if isinstance(max_batch_size, bool) or not isinstance(max_batch_size, int) or max_batch_size <= 0:
            raise ValueError("max_batch_size must be a positive integer.")
        self.max_batch_size = max_batch_size
        self._queue: deque[GenerationRequest] = deque()
        self._active: dict[str, GenerationRequest] = {}

    def submit(self, request: GenerationRequest) -> None:
        if not isinstance(request, GenerationRequest) or not request.request_id:
            raise ValueError("request must have a non-empty request_id.")
        if request.request_id in self._active or any(x.request_id == request.request_id for x in self._queue):
            raise ValueError("request_id must be unique while queued or active.")
        self._queue.append(request)

    def next_batch(self) -> list[GenerationRequest]:
        available = self.max_batch_size - len(self._active)
        batch = [self._queue.popleft() for _ in range(min(available, len(self._queue)))]
        self._active.update((x.request_id, x) for x in batch)
        return batch

    def complete(self, request_id: str) -> GenerationRequest:
        try:
            return self._active.pop(request_id)
        except KeyError as exc:
            raise KeyError(f"unknown active request: {request_id}") from exc

    def cancel(self, request_id: str) -> bool:
        if request_id in self._active:
            del self._active[request_id]
            return True
        before = len(self._queue)
        self._queue = deque(x for x in self._queue if x.request_id != request_id)
        return len(self._queue) != before

    @property
    def queued_count(self) -> int:
        return len(self._queue)

    @property
    def active_count(self) -> int:
        return len(self._active)


class DynamicInt8Linear(nn.Module):
    """Inference-only dynamic INT8 weight quantization for Linear layers."""
    def __init__(self, module: nn.Linear) -> None:
        super().__init__()
        if not isinstance(module, nn.Linear):
            raise TypeError("module must be nn.Linear.")
        self.linear = torch.ao.quantization.quantize_dynamic(
            module.cpu().eval(), {nn.Linear}, dtype=torch.qint8
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.linear(inputs)


def quantize_dynamic_int8(module: nn.Module) -> nn.Module:
    """Return a CPU inference copy with supported Linear weights dynamically INT8-quantized."""
    if not isinstance(module, nn.Module):
        raise TypeError("module must be a torch.nn.Module.")
    return torch.ao.quantization.quantize_dynamic(
        module.cpu().eval(), {nn.Linear}, dtype=torch.qint8
    )


def memory_snapshot(device: str | torch.device = "cpu") -> dict[str, int | str]:
    """Return process-independent PyTorch allocator statistics for a device."""
    target = torch.device(device)
    result: dict[str, int | str] = {"device": str(target)}
    if target.type == "cuda" and torch.cuda.is_available():
        result.update({
            "allocated_bytes": int(torch.cuda.memory_allocated(target)),
            "reserved_bytes": int(torch.cuda.memory_reserved(target)),
            "peak_allocated_bytes": int(torch.cuda.max_memory_allocated(target)),
        })
    else:
        result.update({"allocated_bytes": 0, "reserved_bytes": 0, "peak_allocated_bytes": 0})
    return result


class GenerationProfiler:
    """Small monotonic-clock profiler for generation stages."""
    def __init__(self) -> None:
        self._started: dict[str, float] = {}
        self._durations: dict[str, list[float]] = {}

    def start(self, name: str) -> None:
        if not name or name in self._started:
            raise ValueError("stage name must be non-empty and not already running.")
        self._started[name] = time.perf_counter()

    def stop(self, name: str) -> float:
        if name not in self._started:
            raise KeyError(f"stage is not running: {name}")
        elapsed = time.perf_counter() - self._started.pop(name)
        self._durations.setdefault(name, []).append(elapsed)
        return elapsed

    def summary(self) -> dict[str, dict[str, float | int]]:
        return {
            name: {
                "count": len(values),
                "total_seconds": sum(values),
                "mean_seconds": sum(values) / len(values),
                "min_seconds": min(values),
                "max_seconds": max(values),
            }
            for name, values in self._durations.items()
        }

    def reset(self) -> None:
        if self._started:
            raise RuntimeError("cannot reset while stages are running.")
        self._durations.clear()


def shard_state_dict(state: dict[str, torch.Tensor], max_shard_bytes: int
                     ) -> list[dict[str, torch.Tensor]]:
    """Partition a state dict by whole tensors without splitting parameter values."""
    if isinstance(max_shard_bytes, bool) or not isinstance(max_shard_bytes, int) or max_shard_bytes <= 0:
        raise ValueError("max_shard_bytes must be a positive integer.")
    if not isinstance(state, dict):
        raise TypeError("state must be a state dictionary.")
    shards: list[dict[str, torch.Tensor]] = []
    current: dict[str, torch.Tensor] = {}
    current_bytes = 0
    for name, tensor in state.items():
        if not isinstance(name, str) or not isinstance(tensor, torch.Tensor):
            raise TypeError("state_dict entries must map string names to tensors.")
        size = tensor.numel() * tensor.element_size()
        if current and current_bytes + size > max_shard_bytes:
            shards.append(current)
            current, current_bytes = {}, 0
        current[name] = tensor
        current_bytes += size
        if size > max_shard_bytes:
            shards.append(current)
            current, current_bytes = {}, 0
    if current:
        shards.append(current)
    return shards


def merge_shards(shards: Iterable[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    """Reconstruct a state dict, rejecting duplicate parameter names."""
    merged: dict[str, torch.Tensor] = {}
    for shard in shards:
        if not isinstance(shard, dict):
            raise TypeError("each shard must be a dictionary.")
        overlap = merged.keys() & shard.keys()
        if overlap:
            raise ValueError(f"duplicate tensor names across shards: {sorted(overlap)}")
        merged.update(shard)
    return merged
