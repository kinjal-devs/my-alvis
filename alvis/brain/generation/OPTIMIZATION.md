# Generation Optimization

Layer 9 provides functional inference optimizations and reference serving
primitives. This document separates tested implementations from hardware-
dependent production optimizations.

## Implemented foundations

- **Incremental KV cache:** per-layer K/V caching is integrated with decoder
  attention, the Transformer forward path, and autoregressive generation.
  Cached incremental logits are tested against full-context logits.
- **Paged KV storage:** `PagedKVCache` allocates fixed-size pages, tracks
  per-layer/per-request block tables, and supports append, gather, truncate,
  release, and reuse. `generate_paged` integrates it with single-sequence
  autoregressive generation and is tested against ordinary greedy decoding.
  The current attention interface gathers page contents into contiguous
  tensors; a fused zero-copy paged-attention kernel is not implemented.
- **Efficient attention:** PyTorch scaled-dot-product attention (SDPA) is used
  with a stable fallback. PyTorch chooses eligible fused kernels at runtime;
  no particular FlashAttention kernel or speedup is guaranteed.
- **Quantization:** dynamic CPU INT8 quantization for supported Linear layers
  and portable signed INT4 weight-only quantization are implemented. INT4
  weights are packed two values per byte with per-output-channel scales and
  dequantized on each forward. This is a storage/reference implementation,
  not an optimized INT4 compute kernel.
- **Memory management:** CUDA allocator snapshots, CPU process RSS telemetry,
  KV-cache memory estimates, and unused CUDA allocator cleanup are available.
  Automatic memory-pressure scheduling and OOM recovery policies are not.
- **Speculative decoding:** rejection-sampled draft/target decoding includes
  target verification, correction sampling, and bonus tokens. It supports one
  request at a time and recomputes full contexts; it does not yet reuse target
  or draft KV caches.
- **Continuous batching:** bounded FIFO admission and a token-level executor
  batch active requests, handle differing prompt lengths and independent
  sampling/stop settings, and refill freed slots between decode steps. The
  reference executor recomputes contexts; per-request paged cache slot
  packing and in-flight cancellation are not implemented.
- **Parallel inference:** a pipeline-sharded wrapper places contiguous model
  blocks on multiple devices and transfers activations between them.
  DataParallel replicates the full model across CUDA devices. These are
  single-process strategies; tensor parallelism, distributed coordination,
  and overlapped pipeline microbatches are not implemented.
- **Model sharding:** tensor-aligned state-dict sharding, checkpoint
  persistence, SHA-256 verification, safe weights-only loading, and layer-wise
  model placement are implemented.
- **Performance profiling:** stage timing, time-to-first-token, end-to-end
  latency, tokens/second, and CUDA peak allocated memory are measured by the
  profiling helpers.

## Public APIs

- `KVCache`, `PagedKVCache`, `generate_paged`, `estimate_kv_cache_bytes`
- `quantize_dynamic_int8`, `DynamicInt8Linear`, `quantize_int4_weight_only`, `Int4Linear`
- `memory_snapshot`, `clear_device_cache`
- `GenerationProfiler`, `benchmark_generation`
- `ContinuousBatchScheduler`, `GenerationRequest`
- `ContinuousGenerationRequest`, `generate_continuous_batch`
- `wrap_data_parallel`, `PipelineShardedModel`, `shard_model_across_devices`, `create_parallel_inference_model`
- `shard_state_dict`, `merge_shards`, `save_sharded_checkpoint`, `load_sharded_checkpoint`
- `speculative_generate`

## Remaining hardware-dependent acceptance gates

- Fused paged attention that consumes page tables without gathering K/V into
  contiguous tensors.
- INT4/activation quantization kernels and quality/performance measurements on
  a trained checkpoint.
- Speculative decoding with KV-cache reuse and measured acceptance/latency.
- Continuous batching with per-request paged-cache slot packing, streaming
  cancellation during an in-flight model step, and serving stress tests.
- Tensor parallelism and distributed multi-node inference.
- Overlapped pipeline microbatches and communication profiling.
- Multi-GPU execution tests and performance baselines on actual target hardware.
- Representative trained-checkpoint throughput, memory, and latency regression
  thresholds.

## Acceptance status

The functional reference implementations are covered by unit and integration
tests. Hardware-dependent speedups are not claimed without a trained
checkpoint and measurements on the target hardware. Layer 9 can be considered
functionally implemented once the generation, quantization, cache, batching,
sharding, and profiling test suites pass; specialized fused kernels and
distributed-scale optimizations remain a separate performance tier.
