"""Tests for generation optimization primitives."""
import unittest
import torch
from torch import nn

from alvis.brain.generation.optimization import (
    KVCache, GenerationRequest, ContinuousBatchScheduler,
    quantize_dynamic_int8, memory_snapshot, GenerationProfiler,
    shard_state_dict, merge_shards,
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


if __name__ == "__main__":
    unittest.main()
