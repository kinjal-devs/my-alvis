"""Tests for generation optimization primitives."""
import unittest
import tempfile
from pathlib import Path
import torch
from torch import nn

from alvis.brain.generation.optimization import (
    KVCache, GenerationRequest, ContinuousBatchScheduler,
    quantize_dynamic_int8, memory_snapshot, GenerationProfiler,
    shard_state_dict, merge_shards, estimate_kv_cache_bytes,
    clear_device_cache, save_sharded_checkpoint, load_sharded_checkpoint,
    benchmark_generation, shard_model_across_devices,
)


class KVCacheTests(unittest.TestCase):
    def test_append_and_reset(self):
        cache = KVCache(2)
        k = torch.randn(2, 3, 1, 4)
        v = torch.randn_like(k)
        key, value = cache.update(0, k, v)
        self.assertEqual(key.shape[-2], 1)
        key, value = cache.update(0, k, v)
        self.assertEqual(key.shape[-2], 2)
        self.assertEqual(cache.sequence_length, 2)
        cache.reset()
        self.assertEqual(cache.sequence_length, 0)
        self.assertIsNone(cache.get(0))

    def test_rejects_incompatible_append(self):
        cache = KVCache(1)
        cache.update(0, torch.zeros(1, 2, 1, 4), torch.zeros(1, 2, 1, 4))
        with self.assertRaises(ValueError):
            cache.update(0, torch.zeros(1, 3, 1, 4), torch.zeros(1, 3, 1, 4))

    def test_reorder_batch(self):
        cache = KVCache(1)
        values = torch.arange(3.0).view(3, 1, 1, 1)
        cache.update(0, values, values)
        key, _ = cache.get(0)
        cache.reorder(torch.tensor([2, 0]))
        key, _ = cache.get(0)
        self.assertTrue(torch.equal(key[:, 0, 0, 0], torch.tensor([2.0, 0.0])))


class SchedulerTests(unittest.TestCase):
    def test_fifo_capacity_completion_and_cancel(self):
        scheduler = ContinuousBatchScheduler(2)
        scheduler.submit(GenerationRequest("a"))
        scheduler.submit(GenerationRequest("b"))
        scheduler.submit(GenerationRequest("c"))
        batch = scheduler.next_batch()
        self.assertEqual([x.request_id for x in batch], ["a", "b"])
        self.assertEqual(scheduler.active_count, 2)
        scheduler.complete("a")
        self.assertEqual([x.request_id for x in scheduler.next_batch()], ["c"])
        self.assertTrue(scheduler.cancel("b"))
        self.assertEqual(scheduler.active_count, 1)

    def test_duplicate_ids_rejected(self):
        scheduler = ContinuousBatchScheduler(1)
        scheduler.submit(GenerationRequest("same"))
        with self.assertRaises(ValueError):
            scheduler.submit(GenerationRequest("same"))


class QuantizationTests(unittest.TestCase):
    def test_dynamic_int8_linear_runs(self):
        model = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 2)).eval()
        quantized = quantize_dynamic_int8(model)
        result = quantized(torch.randn(3, 4))
        self.assertEqual(tuple(result.shape), (3, 2))
        self.assertTrue(model.training is False)

    def test_quantization_does_not_change_source_device_or_mode(self):
        model = nn.Linear(4, 2).train()
        before = model.weight.detach().clone()
        quantized = quantize_dynamic_int8(model)
        self.assertTrue(model.training)
        self.assertEqual(model.weight.device.type, "cpu")
        self.assertTrue(torch.equal(model.weight, before))
        self.assertIsNot(model, quantized)


class Int4QuantizationTests(unittest.TestCase):
    def test_int4_quantized_linear_preserves_shape_and_is_close(self):
        from alvis.brain.generation.quantization import Int4Linear
        torch.manual_seed(7)
        layer = nn.Linear(7, 5)
        quantized = Int4Linear(layer)
        inputs = torch.randn(4, 7)
        expected = layer(inputs)
        actual = quantized(inputs)
        self.assertEqual(actual.shape, expected.shape)
        self.assertTrue(torch.isfinite(actual).all())
        self.assertLess((expected - actual).abs().max().item(), 0.25)

    def test_int4_pack_unpack_signed_values_and_odd_count(self):
        from alvis.brain.generation.quantization import _pack_int4, _unpack_int4
        values = torch.tensor([-8, -7, -1, 0, 1, 6, 7], dtype=torch.int8)
        packed = _pack_int4(values)
        restored = _unpack_int4(packed, values.numel())
        self.assertTrue(torch.equal(restored, values))

    def test_int4_recursive_quantization_is_independent_and_cpu(self):
        from alvis.brain.generation.quantization import Int4Linear, quantize_int4_weight_only
        model = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Sequential(nn.Linear(8, 2))).train()
        before = {name: value.detach().clone() for name, value in model.state_dict().items()}
        quantized = quantize_int4_weight_only(model)
        self.assertIsNot(model, quantized)
        self.assertTrue(model.training)
        self.assertIsInstance(quantized[0], Int4Linear)
        self.assertIsInstance(quantized[2][0], Int4Linear)
        self.assertFalse(quantized.training)
        self.assertTrue(all(torch.equal(before[name], value) for name, value in model.state_dict().items()))
        self.assertEqual(quantized(torch.randn(2, 4)).shape, (2, 2))

    def test_int4_handles_biasless_and_zero_weight_layers(self):
        from alvis.brain.generation.quantization import Int4Linear
        layer = nn.Linear(3, 2, bias=False)
        with torch.no_grad():
            layer.weight.zero_()
        quantized = Int4Linear(layer)
        result = quantized(torch.ones(2, 3))
        self.assertTrue(torch.equal(result, torch.zeros(2, 2)))

    def test_int4_rejects_non_linear_and_non_module(self):
        from alvis.brain.generation.quantization import Int4Linear, quantize_int4_weight_only
        with self.assertRaises(TypeError):
            Int4Linear(nn.ReLU())
        with self.assertRaises(TypeError):
            quantize_int4_weight_only(object())


class ProfilingAndMemoryTests(unittest.TestCase):
    def test_profiler_records_stage(self):
        profiler = GenerationProfiler()
        profiler.start("decode")
        elapsed = profiler.stop("decode")
        self.assertGreaterEqual(elapsed, 0.0)
        self.assertEqual(profiler.summary()["decode"]["count"], 1)
        with self.assertRaises(KeyError):
            profiler.stop("decode")

    def test_memory_snapshot_shape(self):
        snapshot = memory_snapshot("cpu")
        self.assertEqual(snapshot["device"], "cpu")
        self.assertIn("allocated_bytes", snapshot)
        self.assertIn("process_rss_bytes", snapshot)
        self.assertGreaterEqual(snapshot["process_rss_bytes"], 0)


class ShardingTests(unittest.TestCase):
    def test_round_trip_and_oversized_tensor(self):
        state = {"a": torch.zeros(4), "b": torch.ones(20), "c": torch.arange(3)}
        shards = shard_state_dict(state, 16)
        restored = merge_shards(shards)
        self.assertEqual(set(restored), set(state))
        for key in state:
            self.assertTrue(torch.equal(restored[key], state[key]))

    def test_duplicate_names_rejected(self):
        with self.assertRaises(ValueError):
            merge_shards([{"x": torch.zeros(1)}, {"x": torch.ones(1)}])



class ExtendedOptimizationTests(unittest.TestCase):
    def test_kv_cache_memory_estimate(self):
        self.assertEqual(estimate_kv_cache_bytes(1, 2, 4, 8, 16, torch.float16), 4096)
        with self.assertRaises(ValueError):
            estimate_kv_cache_bytes(0, 2, 4, 8, 16)

    def test_sharded_checkpoint_round_trip_and_integrity(self):
        state = {"weight": torch.randn(8, 8), "bias": torch.randn(8)}
        with tempfile.TemporaryDirectory() as directory:
            save_sharded_checkpoint(state, directory, 64)
            restored = load_sharded_checkpoint(directory)
            self.assertEqual(set(restored), set(state))
            self.assertTrue(torch.equal(restored["weight"], state["weight"]))
            shard = next(Path(directory).glob("shard-*.pt"))
            shard.write_bytes(shard.read_bytes() + b"corruption")
            with self.assertRaises(ValueError):
                load_sharded_checkpoint(directory)

    def test_clear_device_cache_is_safe_without_cuda(self):
        if not torch.cuda.is_available():
            self.assertFalse(clear_device_cache("cuda"))


    def test_pipeline_sharded_model_matches_unsharded_logits(self):
        from alvis.brain.neural_network import ALVISTransformerLM, TransformerConfig
        model = ALVISTransformerLM(TransformerConfig(
            vocab_size=16, d_model=8, n_heads=2, n_layers=2,
            d_ff=16, max_seq_len=8, dropout=0.0,
        )).eval()
        sharded = shard_model_across_devices(model, ["cpu", "cpu"])
        tokens = torch.tensor([[1, 4, 5]])
        with torch.inference_mode():
            expected = model(tokens)["logits"]
            actual = sharded(tokens)["logits"]
        self.assertTrue(torch.allclose(expected, actual, atol=1e-6, rtol=1e-5))

    def test_parallel_inference_factory_pipeline_strategy(self):
        from alvis.brain.generation import create_parallel_inference_model
        from alvis.brain.neural_network import ALVISTransformerLM, TransformerConfig
        model = ALVISTransformerLM(TransformerConfig(
            vocab_size=16, d_model=8, n_heads=2, n_layers=2,
            d_ff=16, max_seq_len=8, dropout=0.0,
        )).eval()
        parallel = create_parallel_inference_model(model, ["cpu", "cpu"], strategy="pipeline")
        tokens = torch.tensor([[1, 3, 4]])
        with torch.inference_mode():
            expected = model(tokens)["logits"]
            actual = parallel(tokens)["logits"]
        self.assertTrue(torch.allclose(expected, actual, atol=1e-6, rtol=1e-5))

    def test_parallel_inference_factory_rejects_invalid_strategy_and_devices(self):
        from alvis.brain.generation import create_parallel_inference_model
        model = nn.Linear(2, 2)
        with self.assertRaises(ValueError):
            create_parallel_inference_model(model, ["cpu"], strategy="pipeline")
        with self.assertRaises(ValueError):
            create_parallel_inference_model(model, ["cpu", "cpu"], strategy="unknown")
        with self.assertRaises(TypeError):
            create_parallel_inference_model(model, ["cuda:0", "cuda:1"], strategy="data")

    def test_benchmark_reports_real_metrics(self):
        from alvis.brain.neural_network import ALVISTransformerLM, TransformerConfig
        model = ALVISTransformerLM(TransformerConfig(
            vocab_size=16, d_model=8, n_heads=2, n_layers=1,
            d_ff=16, max_seq_len=8, dropout=0.0,
        )).eval()
        result = benchmark_generation(model, torch.tensor([[1, 4]]),
                                      max_new_tokens=2, warmup=0, repeats=1)
        self.assertEqual(result["generated_tokens"], 2)
        self.assertGreaterEqual(result["time_to_first_token_seconds"], 0.0)
        self.assertGreaterEqual(result["tokens_per_second"], 0.0)

if __name__ == "__main__":
    unittest.main()
