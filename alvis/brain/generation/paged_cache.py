"""Fixed-capacity paged KV storage with per-sequence block tables."""
from __future__ import annotations

import torch


class PagedKVCache:
    """Inference cache backed by fixed-size pages and a reusable page pool.

    Input/output tensors use (batch, heads, sequence, head_dim). Sequence IDs
    identify independent requests. Pages are allocated lazily from a fixed pool;
    truncate/release returns pages to the free list. This storage primitive can
    be used by serving schedulers that own per-request cache lifecycle.
    """
    def __init__(self, *, num_layers: int, num_heads: int, head_dim: int,
                 block_size: int, max_blocks: int,
                 device: str | torch.device = "cpu",
                 dtype: torch.dtype = torch.float32) -> None:
        dims = (num_layers, num_heads, head_dim, block_size, max_blocks)
        if any(isinstance(x, bool) or not isinstance(x, int) or x <= 0 for x in dims):
            raise ValueError("cache dimensions must be positive integers.")
        if not dtype.is_floating_point:
            raise TypeError("cache dtype must be floating point.")
        self.num_layers, self.num_heads, self.head_dim = num_layers, num_heads, head_dim
        self.block_size, self.max_blocks = block_size, max_blocks
        self.device, self.dtype = torch.device(device), dtype
        self._storage = torch.empty(
            (num_layers, max_blocks, 2, num_heads, block_size, head_dim),
            device=self.device, dtype=dtype,
        )
        self._free = list(range(max_blocks - 1, -1, -1))
        self._tables: dict[tuple[int, str], list[int]] = {}
        self._lengths: dict[tuple[int, str], int] = {}

    @property
    def free_blocks(self) -> int:
        return len(self._free)

    def sequence_length(self, sequence_id: str, layer: int = 0) -> int:
        if isinstance(layer, bool) or not isinstance(layer, int) or not 0 <= layer < self.num_layers:
            raise IndexError("layer index is outside this cache.")
        if not isinstance(sequence_id, str) or not sequence_id:
            raise ValueError("sequence_id must be a non-empty string.")
        return self._lengths.get((layer, sequence_id), 0)

    def _ensure_page(self, layer: int, sequence_id: str, block_index: int) -> int:
        table = self._tables.setdefault((layer, sequence_id), [])
        while len(table) <= block_index:
            if not self._free:
                raise RuntimeError("paged KV cache capacity exhausted.")
            table.append(self._free.pop())
        return table[block_index]

    def append(self, layer: int, sequence_ids: list[str],
               keys: torch.Tensor, values: torch.Tensor) -> None:
        if isinstance(layer, bool) or not isinstance(layer, int) or not 0 <= layer < self.num_layers:
            raise IndexError("layer index is outside this cache.")
        if keys.ndim != 4 or values.shape != keys.shape:
            raise ValueError("keys and values must share (batch, heads, seq, head_dim) shape.")
        batch, heads, steps, width = keys.shape
        if not isinstance(sequence_ids, list) or batch != len(sequence_ids):
            raise ValueError("one sequence ID is required for each batch row.")
        if any(not isinstance(item, str) or not item for item in sequence_ids):
            raise ValueError("sequence IDs must be non-empty strings.")
        if len(set(sequence_ids)) != len(sequence_ids):
            raise ValueError("sequence IDs must be unique within a batch.")
        if heads != self.num_heads or width != self.head_dim or steps == 0:
            raise ValueError("key/value shape is incompatible with cache configuration.")
        if keys.device != self.device or values.device != self.device or keys.dtype != self.dtype or values.dtype != self.dtype:
            raise ValueError("key/value device and dtype must match cache storage.")
        # Check capacity before mutating page tables so an exhausted append is atomic.
        required_blocks = 0
        for sequence_id in sequence_ids:
            cache_key = (layer, sequence_id)
            start = self._lengths.get(cache_key, 0)
            current_pages = len(self._tables.get(cache_key, []))
            needed_pages = (start + steps + self.block_size - 1) // self.block_size
            required_blocks += max(0, needed_pages - current_pages)
        if required_blocks > len(self._free):
            raise RuntimeError("paged KV cache capacity exhausted.")

        for row, sequence_id in enumerate(sequence_ids):
            cache_key = (layer, sequence_id)
            start = self._lengths.get(cache_key, 0)
            for offset in range(steps):
                absolute = start + offset
                page = self._ensure_page(layer, sequence_id, absolute // self.block_size)
                slot = absolute % self.block_size
                self._storage[layer, page, 0, :, slot, :].copy_(keys[row, :, offset, :])
                self._storage[layer, page, 1, :, slot, :].copy_(values[row, :, offset, :])
            self._lengths[cache_key] = start + steps

    def get(self, layer: int, sequence_id: str) -> tuple[torch.Tensor, torch.Tensor] | None:
        if isinstance(layer, bool) or not isinstance(layer, int) or not 0 <= layer < self.num_layers:
            raise IndexError("layer index is outside this cache.")
        cache_key = (layer, sequence_id)
        length = self._lengths.get(cache_key, 0)
        if length == 0:
            return None
        pages = self._tables[cache_key]
        keys, values = [], []
        remaining = length
        for page in pages:
            take = min(self.block_size, remaining)
            keys.append(self._storage[layer, page, 0, :, :take, :])
            values.append(self._storage[layer, page, 1, :, :take, :])
            remaining -= take
            if remaining <= 0:
                break
        return torch.cat(keys, dim=1).unsqueeze(0), torch.cat(values, dim=1).unsqueeze(0)

    def truncate(self, sequence_id: str, new_length: int, layer: int = 0) -> None:
        if isinstance(layer, bool) or not isinstance(layer, int) or not 0 <= layer < self.num_layers:
            raise IndexError("layer index is outside this cache.")
        if not isinstance(sequence_id, str) or not sequence_id:
            raise ValueError("sequence_id must be a non-empty string.")
        cache_key = (layer, sequence_id)
        if cache_key not in self._lengths:
            raise KeyError(sequence_id)
        current = self._lengths[cache_key]
        if isinstance(new_length, bool) or not isinstance(new_length, int) or not 0 <= new_length <= current:
            raise ValueError("new_length must be between zero and the current sequence length.")
        keep_pages = (new_length + self.block_size - 1) // self.block_size
        table = self._tables[cache_key]
        released = table[keep_pages:]
        self._free.extend(released)
        del table[keep_pages:]
        self._lengths[cache_key] = new_length
        if new_length == 0:
            self.release(sequence_id, layer)

    def release(self, sequence_id: str, layer: int | None = None) -> bool:
        if not isinstance(sequence_id, str) or not sequence_id:
            raise ValueError("sequence_id must be a non-empty string.")
        if layer is not None and (isinstance(layer, bool) or not isinstance(layer, int) or not 0 <= layer < self.num_layers):
            raise IndexError("layer index is outside this cache.")
        layers = range(self.num_layers) if layer is None else (layer,)
        released = False
        for layer_index in layers:
            cache_key = (layer_index, sequence_id)
            if cache_key in self._lengths:
                self._free.extend(self._tables.pop(cache_key, []))
                del self._lengths[cache_key]
                released = True
        return released

    def clear(self) -> None:
        self._free = list(range(self.max_blocks - 1, -1, -1))
        self._tables.clear()
        self._lengths.clear()
