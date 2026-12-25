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
        import copy
        self.linear = torch.ao.quantization.quantize_dynamic(
            copy.deepcopy(module).cpu().eval(), {nn.Linear}, dtype=torch.qint8
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.linear(inputs)


def quantize_dynamic_int8(module: nn.Module) -> nn.Module:
    """Return a CPU inference copy with supported Linear weights dynamically INT8-quantized."""
    if not isinstance(module, nn.Module):
        raise TypeError("module must be a torch.nn.Module.")
    import copy
    return torch.ao.quantization.quantize_dynamic(
        copy.deepcopy(module).cpu().eval(), {nn.Linear}, dtype=torch.qint8
    )


def memory_snapshot(device: str | torch.device = "cpu") -> dict[str, int | str]:
    """Return current process RSS and PyTorch CUDA allocator statistics when available."""
    import os

    target = torch.device(device)
    result: dict[str, int | str] = {"device": str(target)}
    if target.type == "cuda" and torch.cuda.is_available():
        result.update({
            "allocated_bytes": int(torch.cuda.memory_allocated(target)),
            "reserved_bytes": int(torch.cuda.memory_reserved(target)),
            "peak_allocated_bytes": int(torch.cuda.max_memory_allocated(target)),
            "process_rss_bytes": 0,
        })
        return result

    rss = 0
    # Linux provides current resident pages without an optional dependency.
    try:
        with open("/proc/self/statm", "r", encoding="ascii") as statm:
            resident_pages = int(statm.read().split()[1])
        rss = resident_pages * os.sysconf("SC_PAGE_SIZE")
    except (OSError, ValueError, IndexError, AttributeError):
        # Portable fallback where resource is available (ru_maxrss is peak RSS).
        try:
            import resource
            peak = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
            rss = peak if os.name == "nt" else peak * 1024
        except (ImportError, OSError, ValueError):
            rss = 0
    result.update({
        "allocated_bytes": 0,
        "reserved_bytes": 0,
        "peak_allocated_bytes": 0,
        "process_rss_bytes": int(rss),
    })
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


def estimate_kv_cache_bytes(batch_size: int, num_layers: int, num_heads: int,
                            sequence_length: int, head_dim: int,
                            dtype: torch.dtype = torch.float16) -> int:
    """Estimate K+V cache storage bytes (excludes allocator/workspace overhead)."""
    dimensions = (batch_size, num_layers, num_heads, sequence_length, head_dim)
    if any(isinstance(x, bool) or not isinstance(x, int) or x <= 0 for x in dimensions):
        raise ValueError("all cache dimensions must be positive integers.")
    element_size = torch.empty((), dtype=dtype).element_size()
    return 2 * batch_size * num_layers * num_heads * sequence_length * head_dim * element_size


def clear_device_cache(device: str | torch.device = "cuda") -> bool:
    """Release unused CUDA allocator blocks; returns False when CUDA is unavailable."""
    target = torch.device(device)
    if target.type != "cuda" or not torch.cuda.is_available():
        return False
    torch.cuda.empty_cache()
    return True


def wrap_data_parallel(model: nn.Module, device_ids: list[int] | None = None) -> nn.Module:
    """Wrap a model for single-process multi-GPU data parallel inference.

    This replicates the complete model on each GPU; it is not tensor or
    pipeline parallelism and therefore does not make an oversized model fit.
    """
    if not isinstance(model, nn.Module):
        raise TypeError("model must be a torch.nn.Module.")
    if not torch.cuda.is_available() or torch.cuda.device_count() < 2:
        raise RuntimeError("data-parallel inference requires at least two CUDA devices.")
    ids = list(range(torch.cuda.device_count())) if device_ids is None else device_ids
    if len(ids) < 2 or len(set(ids)) != len(ids):
        raise ValueError("device_ids must contain at least two unique CUDA device indices.")
    if any(i < 0 or i >= torch.cuda.device_count() for i in ids):
        raise ValueError("device_ids contains an unavailable CUDA device.")
    wrapped = nn.DataParallel(model.to(torch.device("cuda", ids[0])), device_ids=ids)
    # Preserve the small model metadata surface used by the generation API.
    wrapped.config = model.config
    wrapped.supports_kv_cache = False  # DataParallel cache gathering is not enabled.
    return wrapped


def save_sharded_checkpoint(state: dict[str, torch.Tensor], directory: str,
                            max_shard_bytes: int) -> dict[str, Any]:
    """Persist tensor-only state shards with SHA-256 integrity metadata."""
    import hashlib
    import json
    import os
    from pathlib import Path

    shards = shard_state_dict(state, max_shard_bytes)
    target = Path(directory)
    target.mkdir(parents=True, exist_ok=True)
    entries = []
    for index, shard in enumerate(shards):
        filename = f"shard-{index:05d}.pt"
        temporary = target / (filename + ".tmp")
        final = target / filename
        torch.save(shard, temporary)
        payload = temporary.read_bytes()
        digest = hashlib.sha256(payload).hexdigest()
        os.replace(temporary, final)
        entries.append({"file": filename, "sha256": digest,
                        "tensor_names": sorted(shard)})
    manifest = {"format": "alvis-sharded-state-v1", "shards": entries,
                "tensor_count": len(state)}
    temporary_manifest = target / "manifest.json.tmp"
    temporary_manifest.write_text(json.dumps(manifest, sort_keys=True, indent=2), encoding="utf-8")
    os.replace(temporary_manifest, target / "manifest.json")
    return manifest


def load_sharded_checkpoint(directory: str,
                            map_location: str | torch.device = "cpu") -> dict[str, torch.Tensor]:
    """Load a sharded state dict after validating manifest and every shard hash."""
    import hashlib
    import json
    from pathlib import Path

    root = Path(directory)
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("format") != "alvis-sharded-state-v1" or not isinstance(manifest.get("shards"), list):
        raise ValueError("unsupported or malformed sharded checkpoint manifest.")
    shards = []
    for entry in manifest["shards"]:
        filename = entry.get("file")
        if not isinstance(filename, str) or Path(filename).name != filename:
            raise ValueError("invalid shard filename in manifest.")
        payload = (root / filename).read_bytes()
        if hashlib.sha256(payload).hexdigest() != entry.get("sha256"):
            raise ValueError(f"integrity check failed for {filename}.")
        shard = torch.load(root / filename, map_location=map_location, weights_only=True)
        if not isinstance(shard, dict) or any(not isinstance(k, str) or not isinstance(v, torch.Tensor) for k, v in shard.items()):
            raise ValueError(f"{filename} is not a tensor-only state shard.")
        shards.append(shard)
    merged = merge_shards(shards)
    if len(merged) != manifest.get("tensor_count"):
        raise ValueError("tensor count does not match the manifest.")
    return merged


def benchmark_generation(model: nn.Module, input_ids: torch.Tensor, *,
                         max_new_tokens: int = 32, warmup: int = 1,
                         repeats: int = 3) -> dict[str, float | int]:
    """Measure end-to-end generation latency and throughput on the current device."""
    from .config import GenerationConfig
    from .generator import stream_generate

    if isinstance(warmup, bool) or not isinstance(warmup, int) or warmup < 0:
        raise ValueError("warmup must be a non-negative integer.")
    if isinstance(repeats, bool) or not isinstance(repeats, int) or repeats <= 0:
        raise ValueError("repeats must be a positive integer.")
    if isinstance(max_new_tokens, bool) or not isinstance(max_new_tokens, int) or max_new_tokens < 0:
        raise ValueError("max_new_tokens must be a non-negative integer.")
    device = next(model.parameters()).device
    config = GenerationConfig(max_new_tokens=max_new_tokens)
    for _ in range(warmup):
        generate(model, input_ids, config)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    durations = []
    first_token_latencies = []
    generated_tokens = 0
    for _ in range(repeats):
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        start = time.perf_counter()
        stream = stream_generate(model, input_ids, config)
        try:
            first = next(stream, None)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            first_token_latencies.append(time.perf_counter() - start if first is not None else 0.0)
            count = 1 if first is not None else 0
            for _token in stream:
                count += 1
        finally:
            stream.close()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        durations.append(time.perf_counter() - start)
        generated_tokens = count
    mean_latency = sum(durations) / len(durations)
    result: dict[str, float | int] = {
        "repeats": repeats,
        "mean_latency_seconds": mean_latency,
        "min_latency_seconds": min(durations),
        "max_latency_seconds": max(durations),
        "generated_tokens": generated_tokens,
        "tokens_per_second": generated_tokens / mean_latency if mean_latency else 0.0,
        "time_to_first_token_seconds": sum(first_token_latencies) / len(first_token_latencies),
    }
    if device.type == "cuda":
        result["peak_cuda_memory_bytes"] = int(torch.cuda.max_memory_allocated(device))
    return result


class PipelineShardedModel(nn.Module):
    """Inference wrapper placing contiguous Transformer blocks across devices.

    This is sequential layer-wise model parallelism: activations move between
    devices at layer boundaries. It does not overlap microbatches or implement
    tensor parallelism. Logits are returned to the input device for compatibility
    with the generation API.
    """
    supports_kv_cache = False

    def __init__(self, model: nn.Module, devices: list[str | torch.device]) -> None:
        import copy
        super().__init__()
        if not hasattr(model, "embedding") or not hasattr(model, "blocks") or not hasattr(model, "output_head"):
            raise TypeError("model must be an ALVISTransformerLM-compatible Transformer.")
        if len(devices) < 2:
            raise ValueError("at least two devices are required for layer-wise sharding.")
        self.config = model.config
        self.devices = [torch.device(device) for device in devices]
        self.embedding = copy.deepcopy(model.embedding).to(self.devices[0])
        self.blocks = nn.ModuleList()
        for index, block in enumerate(model.blocks):
            device_index = min(index * len(self.devices) // max(1, len(model.blocks)), len(self.devices) - 1)
            self.blocks.append(copy.deepcopy(block).to(self.devices[device_index]))
        self.final_norm = copy.deepcopy(model.final_norm).to(self.devices[-1])
        self.output_head = copy.deepcopy(model.output_head)
        if self.config.tie_word_embeddings:
            # Keep an independent output copy because embedding and head may
            # live on different devices.
            tied = self.output_head.projection.weight.detach().clone().to(self.devices[-1])
            self.output_head.projection.weight = nn.Parameter(tied)
        self.output_head.to(self.devices[-1])
        self.eval()

    def forward(self, input_ids: torch.Tensor,
                attention_mask: torch.Tensor | None = None,
                labels: torch.Tensor | None = None,
                position_ids: torch.Tensor | None = None):
        if input_ids.ndim != 2:
            raise ValueError("input_ids must have shape (batch, sequence).")
        input_device = input_ids.device
        first = self.devices[0]
        ids = input_ids.to(first)
        mask = None if attention_mask is None else attention_mask.to(first)
        positions = None if position_ids is None else position_ids.to(first)
        hidden = self.embedding(ids, mask, positions)
        for block, device in zip(self.blocks, [
            self.devices[min(i * len(self.devices) // max(1, len(self.blocks)), len(self.devices) - 1)]
            for i in range(len(self.blocks))
        ]):
            hidden = hidden.to(device)
            block_mask = None if attention_mask is None else attention_mask.to(device)
            hidden = block(hidden, block_mask)
        logits = self.output_head(self.final_norm(hidden)).to(input_device)
        loss = None
        if labels is not None:
            targets = labels[:, 1:].to(input_device).long().clone()
            if attention_mask is not None:
                targets.masked_fill_(~attention_mask[:, 1:].to(input_device), -100)
            loss = torch.nn.functional.cross_entropy(
                logits[:, :-1, :].contiguous().view(-1, self.config.vocab_size),
                targets.contiguous().view(-1), ignore_index=-100,
            )
        return {"logits": logits, "loss": loss}


def shard_model_across_devices(model: nn.Module,
                               devices: list[str | torch.device]) -> PipelineShardedModel:
    """Create a layer-wise inference copy distributed across the supplied devices."""
    return PipelineShardedModel(model, devices)
