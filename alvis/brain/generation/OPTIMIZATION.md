# Generation Optimization

This module contains optimization building blocks used by the generation
runtime. It is intentionally not presented as a complete serving engine.

## Implemented primitives

- `KVCache`: per-layer append-only K/V storage with reset, lookup, and batch
  reordering. It is a cache container; the current Transformer attention/model
  forward path has not yet been converted to consume it.
- Efficient attention: `CausalSelfAttention` already dispatches to PyTorch
  scaled-dot-product attention (SDPA) when available, with a numerically stable
  fallback. Flash kernels are selected by PyTorch only when the device, dtype,
  and mask permit them; this project does not promise a particular kernel.
- Dynamic INT8 quantization: inference-only CPU quantization of supported
  `nn.Linear` modules. It is not a static/activation quantization or INT4 path.
- Memory snapshots: CUDA allocator statistics when CUDA is available; CPU
  process RSS is not measured by this helper.
- `GenerationProfiler`: monotonic timing of caller-labelled stages.
- `ContinuousBatchScheduler`: FIFO admission, capacity tracking, completion,
  and cancellation. It does not itself run model steps or merge token tensors.
- State-dict sharding: partition and reconstruct tensors by byte budget. This
  is file-layout preparation, not distributed tensor/layer execution.

## Not yet implemented

- Model-integrated incremental KV-cache decoding and cache parity tests against
  full-context decoding.
- Speculative decoding with draft/target verification and sampling-correct
  acceptance.
- A serving loop that continuously batches independent requests and handles
  per-request token state.
- Data/tensor/pipeline parallel inference and distributed communication.
- End-to-end shard save/load, device placement, and cross-device execution.
- INT4, static activation quantization, quantization-aware training, and
  quality/performance evaluation on representative checkpoints.
- Hardware-specific profiling, benchmark harness, and before/after results.

## Correctness and deployment notes

The KV cache stores detached tensors and must only be used for inference. The
continuous scheduler is an admission-control primitive; callers remain
responsible for executing and completing requests. Quantization changes
numerical behavior and must be evaluated on a trained checkpoint before use.
No speedup is claimed without measurements on the target hardware.

## Acceptance status

- [x] Reusable KV cache storage primitive and tests.
- [x] SDPA attention path existed before this module and remains covered by
  neural-network attention tests.
- [x] Dynamic CPU INT8 linear quantization primitive and smoke test.
- [x] Memory allocator snapshot helper and timing profiler tests.
- [x] FIFO request scheduler primitive and tests.
- [x] State-dict shard partition/reconstruction primitives and tests.
- [ ] Full integration and acceptance tests for all nine Layer 9 components.
