# Generation Optimization

Layer 9 contains reusable optimization paths and serving primitives. The
status below distinguishes functional reference implementations from
production-scale execution systems.

## Implemented and tested foundations

- **KV cache:** per-layer K/V cache is integrated into causal attention,
  decoder blocks, Transformer forward, and autoregressive generation. Cached
  incremental logits are compared with full-context logits. The cache grows by
  concatenation, so a paged/preallocated cache remains future optimization.
- **Efficient attention:** the decoder uses PyTorch scaled-dot-product
  attention (SDPA) with a stable fallback. PyTorch selects eligible fused
  kernels at runtime; no particular FlashAttention kernel or speedup is
  guaranteed.
- **Quantization:** dynamic CPU INT8 quantization for supported Linear layers.
  INT4, static activation quantization, and quantization-aware training are
  not implemented.
- **Memory management:** CUDA allocator snapshots, cache-size estimation, and
  unused CUDA allocator cleanup. CPU process RSS monitoring and automated
  memory-pressure policies are not implemented.
- **Speculative decoding:** rejection-sampled draft/target decoding with
  target verification, correction sampling, and bonus tokens. Current
  reference implementation supports one request at a time and uses
  full-context forwards rather than KV-cache reuse.
- **Continuous batching:** bounded FIFO admission scheduler plus
  `generate_continuous_batch`, a token-level executor that batches active
  requests, handles different prompt lengths and independent sampling/stop
  settings, and refills freed slots on subsequent decode steps. The reference
  executor recomputes contexts; per-request KV-cache slot packing remains a
  backend optimization.
- **Parallel inference:** optional PyTorch single-process multi-GPU
  DataParallel wrapper. This replicates the whole model on each device; it is
  not tensor parallelism. A layer-wise sequential multi-device inference
  wrapper is also available; it moves activations between contiguous block
  partitions but does not overlap microbatches.
- **Model sharding:** tensor-aligned state-dict sharding, checkpoint
  persistence, SHA-256 verification, safe weights-only loading, and a
  layer-wise inference wrapper that places contiguous Transformer blocks on
  supplied devices. Tensor-slice sharding and concurrent pipeline scheduling
  remain future work.
- **Performance profiling:** stage timing, actual time-to-first-token,
  end-to-end latency, tokens/second, and CUDA peak allocated memory.

## Public APIs

- `KVCache`, `estimate_kv_cache_bytes`
- `quantize_dynamic_int8`, `DynamicInt8Linear`, `quantize_int4_weight_only`, `Int4Linear`
- `memory_snapshot`, `clear_device_cache`
- `GenerationProfiler`, `benchmark_generation`
- `ContinuousBatchScheduler`, `GenerationRequest`
- `ContinuousGenerationRequest`, `generate_continuous_batch`
- `wrap_data_parallel`, `PipelineShardedModel`, `shard_model_across_devices`, `create_parallel_inference_model`
- `shard_state_dict`, `merge_shards`
- `save_sharded_checkpoint`, `load_sharded_checkpoint`
- `speculative_generate`

## Remaining production acceptance gates

- Preallocated/paged KV cache, cache eviction policies, and long-run memory
  stress tests.
- Hardware-specific SDPA/FlashAttention benchmarks and backend controls.
- INT4 and static/activation quantization, with measured quality regressions
  on a trained checkpoint.
- CPU memory telemetry and robust out-of-memory recovery policies.
- Speculative decoding with KV caches, batched requests, and measured
  acceptance/latency improvements.
- Per-request KV-cache slot packing and cancellation during an in-flight
  model step; the current reference executor refills between decode steps.
- Tensor parallelism, pipeline parallelism, distributed coordination, and
  communication profiling.
- Multi-device model placement and execution from saved shards.
- Representative hardware benchmark baselines and regression thresholds.

## Acceptance status

The primitives have unit/integration coverage in the generation test suite.
Layer 9 as a whole remains **in progress** until the remaining production
acceptance gates are implemented and tested. No speedup or model-quality
improvement is claimed without measurements on a trained checkpoint and
target hardware.
