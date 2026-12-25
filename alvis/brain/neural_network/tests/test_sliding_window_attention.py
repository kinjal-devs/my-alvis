"""Tests for bounded causal attention windows."""
import unittest

import torch

from alvis.brain.neural_network.attention import CausalSelfAttention
from alvis.brain.neural_network.config import TransformerConfig


class SlidingWindowAttentionTests(unittest.TestCase):
    def test_attention_mask_is_causal_and_bounded(self):
        module = CausalSelfAttention(8, 2, dropout=0.0, sliding_window_size=2)
        captured = {}
        def fake_attention(query, key, value, allowed):
            captured["allowed"] = allowed.detach().cpu()
            return torch.zeros_like(query)
        module._attention = fake_attention
        module.eval()
        module(torch.randn(1, 4, 8))
        expected = torch.tensor([
            [True, False, False, False],
            [True, True, False, False],
            [False, True, True, False],
            [False, False, True, True],
        ])
        self.assertTrue(torch.equal(captured["allowed"][0, 0], expected))

    def test_padding_keys_remain_masked_with_sliding_window(self):
        module = CausalSelfAttention(8, 2, dropout=0.0, sliding_window_size=3)
        captured = {}
        def fake_attention(query, key, value, allowed):
            captured["allowed"] = allowed.detach().cpu()
            return torch.zeros_like(query)
        module._attention = fake_attention
        module.eval()
        mask = torch.tensor([[True, False, True, True]])
        module(torch.randn(1, 4, 8), mask)
        allowed = captured["allowed"][0, 0]
        self.assertFalse(allowed[2, 1])
        self.assertTrue(allowed[2, 0])
        self.assertTrue(allowed[2, 2])
        self.assertFalse(allowed[0, 2])

    def test_rejects_invalid_window_sizes(self):
        for value in (0, -1, True, 1.5):
            with self.subTest(value=value), self.assertRaises(ValueError):
                CausalSelfAttention(8, 2, sliding_window_size=value)
        with self.assertRaises(ValueError):
            TransformerConfig(vocab_size=32, sliding_window_size=0)


if __name__ == "__main__":
    unittest.main()
