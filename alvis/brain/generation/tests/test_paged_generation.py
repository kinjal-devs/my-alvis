"""Integration tests for page-backed incremental generation."""
import unittest
import torch

from alvis.brain.neural_network import ALVISTransformerLM, TransformerConfig
from alvis.brain.generation import (
    GenerationConfig, PagedKVCache, generate, generate_paged,
)


class PagedGenerationTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(37)
        self.model = ALVISTransformerLM(TransformerConfig(
            vocab_size=32, d_model=16, n_heads=4, n_layers=2,
            d_ff=32, max_seq_len=8, dropout=0.0, pad_token_id=0,
        )).eval()

    def make_cache(self, block_size=2, max_blocks=8):
        return PagedKVCache(
            num_layers=2, num_heads=4, head_dim=4,
            block_size=block_size, max_blocks=max_blocks,
            device="cpu", dtype=torch.float32,
        )

    def test_paged_generation_matches_regular_greedy_generation(self):
        prompt = torch.tensor([[1, 5, 7]])
        config = GenerationConfig(max_new_tokens=4, temperature=0.0)
        expected = generate(self.model, prompt, config)
        cache = self.make_cache(max_blocks=8)
        actual = generate_paged(self.model, prompt, cache, config, sequence_id="case")
        self.assertTrue(torch.equal(actual, expected))
        self.assertEqual(cache.sequence_length("case", 0), 7)
        self.assertEqual(cache.sequence_length("case", 1), 7)

    def test_paged_generation_rebuilds_cache_at_context_boundary(self):
        prompt = torch.tensor([[1, 5, 7, 9, 11, 13]])
        config = GenerationConfig(max_new_tokens=4, temperature=0.0)
        cache = self.make_cache(block_size=2, max_blocks=8)
        result = generate_paged(self.model, prompt, cache, config, sequence_id="rollover")
        self.assertEqual(result.shape, (1, 10))
        self.assertLessEqual(cache.sequence_length("rollover", 0), 8)
        self.assertEqual(cache.sequence_length("rollover", 0), cache.sequence_length("rollover", 1))

    def test_paged_generation_validates_cache_model_dimensions(self):
        prompt = torch.tensor([[1, 2]])
        bad = PagedKVCache(
            num_layers=1, num_heads=4, head_dim=4,
            block_size=2, max_blocks=4,
        )
        with self.assertRaises(ValueError):
            generate_paged(self.model, prompt, bad, GenerationConfig(max_new_tokens=1))

    def test_paged_cache_truncate_release_and_page_reuse(self):
        cache = self.make_cache(block_size=2, max_blocks=4)
        keys = torch.arange(48, dtype=torch.float32).reshape(1, 4, 3, 4)
        cache.append(0, ["first"], keys, keys + 1)
        self.assertEqual(cache.sequence_length("first", 0), 3)
        restored, restored_values = cache.get(0, "first")
        self.assertTrue(torch.equal(restored, keys))
        self.assertTrue(torch.equal(restored_values, keys + 1))
        cache.truncate("first", 2, layer=0)
        self.assertEqual(cache.sequence_length("first", 0), 2)
        self.assertTrue(cache.release("first", layer=0))
        self.assertEqual(cache.free_blocks, 4)

    def test_paged_cache_capacity_failure_does_not_leak_pages(self):
        cache = self.make_cache(block_size=2, max_blocks=1)
        keys = torch.ones(1, 4, 3, 4)
        with self.assertRaises(RuntimeError):
            cache.append(0, ["too-large"], keys, keys)
        self.assertEqual(cache.free_blocks, 1)
        self.assertEqual(cache.sequence_length("too-large", 0), 0)

    def test_generation_failure_releases_partial_layer_allocations(self):
        cache = self.make_cache(max_blocks=1)
        with self.assertRaises(RuntimeError):
            generate_paged(
                self.model, torch.tensor([[1, 2]]), cache,
                GenerationConfig(max_new_tokens=1), sequence_id="partial",
            )
        self.assertEqual(cache.free_blocks, 1)
        self.assertEqual(cache.sequence_length("partial", 0), 0)

    def test_paged_generation_restores_training_mode(self):
        self.model.train()
        cache = self.make_cache(max_blocks=8)
        generate_paged(self.model, torch.tensor([[1, 2]]), cache,
                       GenerationConfig(max_new_tokens=1), sequence_id="mode")
        self.assertTrue(self.model.training)


if __name__ == "__main__":
    unittest.main()
