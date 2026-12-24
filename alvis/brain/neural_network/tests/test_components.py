import unittest
import torch

from alvis.brain.neural_network import (
    CausalSelfAttention, LearnedPositionalEncoding, TokenEmbedding,
    TransformerBlock, TransformerConfig,
)

class ComponentTests(unittest.TestCase):
    def test_token_embeddings_shape_and_padding(self):
        layer = TokenEmbedding(300, 24, 0)
        output = layer(torch.tensor([[1, 2, 0], [4, 5, 6]]))
        self.assertEqual(tuple(output.shape), (2, 3, 24))
        self.assertTrue(torch.equal(output[0, 2], torch.zeros(24)))

    def test_embedding_rejects_out_of_range_ids(self):
        with self.assertRaises(ValueError):
            TokenEmbedding(10, 8)(torch.tensor([[10]]))

    def test_embedding_rejects_wrong_rank(self):
        with self.assertRaises(ValueError):
            TokenEmbedding(10, 8)(torch.tensor([1, 2]))

    def test_positions_change_representations(self):
        layer = LearnedPositionalEncoding(16, 8)
        output = layer(torch.zeros(2, 4, 8))
        self.assertEqual(tuple(output.shape), (2, 4, 8))
        self.assertFalse(torch.equal(output[:, 0], output[:, 1]))

    def test_positions_reject_too_long_sequence(self):
        with self.assertRaises(ValueError):
            LearnedPositionalEncoding(3, 8)(torch.zeros(1, 4, 8))

    def test_attention_shape(self):
        output = CausalSelfAttention(32, 4, dropout=0.0)(torch.randn(2, 6, 32))
        self.assertEqual(tuple(output.shape), (2, 6, 32))

    def test_attention_is_causal(self):
        torch.manual_seed(7)
        layer = CausalSelfAttention(16, 4, dropout=0.0).eval()
        original = torch.randn(1, 5, 16)
        changed = original.clone()
        changed[:, 3:, :] += 100
        with torch.no_grad():
            first = layer(original)[:, :3]
            second = layer(changed)[:, :3]
        self.assertTrue(torch.allclose(first, second, atol=1e-6, rtol=1e-5))

    def test_transformer_block_shape_and_gradients(self):
        block = TransformerBlock(16, 4, 64, dropout=0.0)
        hidden = torch.randn(2, 5, 16, requires_grad=True)
        output = block(hidden)
        output.square().mean().backward()
        self.assertEqual(tuple(output.shape), (2, 5, 16))
        self.assertIsNotNone(hidden.grad)
        self.assertTrue(torch.isfinite(hidden.grad).all())

    def test_config_validation(self):
        with self.assertRaises(ValueError):
            TransformerConfig(vocab_size=100, d_model=10, n_heads=3)
        with self.assertRaises(ValueError):
            TransformerConfig(vocab_size=100, dropout=1.0)

if __name__ == "__main__":
    unittest.main()
