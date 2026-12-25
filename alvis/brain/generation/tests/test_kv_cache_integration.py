"""Integration tests for Transformer incremental KV-cache decoding."""
import unittest
import torch

from alvis.brain.neural_network import ALVISTransformerLM, TransformerConfig
from alvis.brain.generation import GenerationConfig, generate


class KVCacheIntegrationTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(123)
        self.model = ALVISTransformerLM(TransformerConfig(
            vocab_size=32, d_model=16, n_heads=4, n_layers=2,
            d_ff=32, max_seq_len=16, dropout=0.0, pad_token_id=0,
        )).eval()

    def test_incremental_logits_match_full_context_logits(self):
        prompt = torch.tensor([[1, 5, 7, 9]])
        next_id = torch.tensor([[11]])
        with torch.inference_mode():
            prefill = self.model(prompt, use_cache=True)
            cached = self.model(
                next_id,
                attention_mask=torch.ones((1, 5), dtype=torch.bool),
                position_ids=torch.tensor([[4]]),
                past_key_values=prefill["past_key_values"],
                use_cache=True,
            )["logits"][:, -1]
            full = self.model(torch.cat((prompt, next_id), dim=1))["logits"][:, -1]
        self.assertTrue(torch.allclose(cached, full, atol=1e-5, rtol=1e-4))

    def test_cache_length_grows_per_layer(self):
        prompt = torch.tensor([[1, 4, 6]])
        with torch.inference_mode():
            result = self.model(prompt, use_cache=True)
            self.assertEqual(len(result["past_key_values"]), 2)
            for key, value in result["past_key_values"]:
                self.assertEqual(key.shape[-2], 3)
                self.assertEqual(value.shape[-2], 3)
            step = self.model(
                torch.tensor([[8]]),
                attention_mask=torch.ones((1, 4), dtype=torch.bool),
                past_key_values=result["past_key_values"],
                use_cache=True,
            )
            for key, _ in step["past_key_values"]:
                self.assertEqual(key.shape[-2], 4)

    def test_generation_uses_cache_and_returns_expected_shape(self):
        prompt = torch.tensor([[1, 4, 6]])
        result = generate(self.model, prompt, GenerationConfig(max_new_tokens=4, seed=5))
        self.assertEqual(tuple(result.shape), (1, 7))

    def test_cached_generation_supports_right_padding(self):
        prompt = torch.tensor([[1, 5, 0], [1, 7, 9]])
        mask = torch.tensor([[True, True, False], [True, True, True]])
        result = generate(self.model, prompt, GenerationConfig(max_new_tokens=2, seed=9), attention_mask=mask)
        self.assertEqual(tuple(result.shape), (2, 5))

    def test_cache_rejects_incorrect_layer_count(self):
        with self.assertRaises(ValueError):
            self.model(torch.tensor([[3]]), past_key_values=())


if __name__ == "__main__":
    unittest.main()
