"""ALVIS autoregressive text generation and inference loading."""
from .config import GenerationConfig
from .generator import generate, stream_generate
from .paged_cache import PagedKVCache
from .paged_generation import generate_paged
from .runtime import load_model
from .pretrained import PretrainedLLM, DEFAULT_PRETRAINED_MODEL
from .sampling import apply_repetition_penalty, filter_logits, select_next_token
from .speculative import speculative_generate
from .quantization import Int4Linear, quantize_int4_weight_only
from .parallel import create_parallel_inference_model
from .continuous import ContinuousGenerationRequest, generate_continuous_batch
from .optimization import (
    KVCache, GenerationRequest, ContinuousBatchScheduler, DynamicInt8Linear,
    quantize_dynamic_int8, memory_snapshot, GenerationProfiler,
    shard_state_dict, merge_shards, estimate_kv_cache_bytes,
    clear_device_cache, wrap_data_parallel, save_sharded_checkpoint,
    load_sharded_checkpoint, benchmark_generation, PipelineShardedModel,
    shard_model_across_devices,
)

__all__ = [
    "GenerationConfig", "generate", "stream_generate", "load_model", "PagedKVCache", "generate_paged", "PretrainedLLM", "DEFAULT_PRETRAINED_MODEL",
    "apply_repetition_penalty", "filter_logits", "select_next_token",
    "KVCache", "GenerationRequest", "ContinuousBatchScheduler",
    "DynamicInt8Linear", "quantize_dynamic_int8", "memory_snapshot",
    "GenerationProfiler", "shard_state_dict", "merge_shards", "speculative_generate", "ContinuousGenerationRequest", "generate_continuous_batch",
    "estimate_kv_cache_bytes", "clear_device_cache", "wrap_data_parallel",
    "save_sharded_checkpoint", "load_sharded_checkpoint", "benchmark_generation",
    "PipelineShardedModel", "shard_model_across_devices",
    "Int4Linear", "quantize_int4_weight_only", "create_parallel_inference_model",
]
