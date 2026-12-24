"""Tests for the complete ALVIS embedding subsystem."""
import unittest
import torch
from alvis.brain.neural_network import (
    ALVISTransformerLM, EmbeddingLayer, LearnedPositionalEncoding,
    SinusoidalPositionalEncoding, TokenEmbedding, TransformerConfig,
)


class TokenEmbeddingTests(unittest.TestCase):
    def test_shape_padding_and_gradient(self):
        layer = TokenEmbedding(32, 12, 0)
        ids = torch.tensor([[1, 2, 0], [3, 4, 5]])
        output = layer(ids)
        self.assertEqual(tuple(output.shape), (2, 3, 12))
        self.assertTrue(torch.equal(output[0, 2], torch.zeros(12)))
        output.sum().backward()
        self.assertTrue(torch.equal(layer.embedding.weight.grad[0], torch.zeros(12)))

    def test_invalid_ids_shapes_and_dtype(self):
        layer = TokenEmbedding(10, 8)
        with self.assertRaises(ValueError): layer(torch.tensor([[10]]))
        with self.assertRaises(ValueError): layer(torch.tensor([1, 2]))
        with self.assertRaises(TypeError): layer(torch.tensor([[1.0, 2.0]]))


class PositionalEncodingTests(unittest.TestCase):
    def test_learned_positions_train(self):
        layer = LearnedPositionalEncoding(12, 7)
        layer(torch.zeros(2, 4, 7)).sum().backward()
        self.assertIsNotNone(layer.position_embeddings.weight.grad)

    def test_sinusoidal_is_buffer_and_handles_odd_width(self):
        layer = SinusoidalPositionalEncoding(12, 7)
        self.assertEqual(len(list(layer.parameters())), 0)
        self.assertIn("position_table", dict(layer.named_buffers()))
        hidden = torch.zeros(2, 4, 7, dtype=torch.float64)
        output = layer(hidden)
        self.assertEqual(output.dtype, torch.float64)
        self.assertTrue(torch.isfinite(output).all())
        self.assertFalse(torch.equal(output[:, 0], output[:, 1]))

    def test_custom_positions_and_validation(self):
        layer = LearnedPositionalEncoding(8, 4)
        hidden = torch.zeros(1, 2, 4)
        ids = torch.tensor([[3, 5]])
        self.assertTrue(torch.allclose(layer(hidden, ids), layer.position_embeddings(ids)))
        with self.assertRaises(ValueError): layer(hidden, torch.tensor([[0, 8]]))
        with self.assertRaises(TypeError): layer(hidden, torch.tensor([[0.0, 1.0]]))


class EmbeddingLayerTests(unittest.TestCase):
    def test_composition_and_automatic_padding_mask(self):
        layer = EmbeddingLayer(20, 8, 10, dropout=0.0)
        output = layer(torch.tensor([[1, 2, 0]]))
        self.assertEqual(tuple(output.shape), (1, 3, 8))
        self.assertTrue(torch.equal(output[:, 2], torch.zeros(1, 8)))

    def test_explicit_mask_and_scale(self):
        layer = EmbeddingLayer(20, 8, 10, dropout=0.0, scale_token_embeddings=True)
        ids = torch.tensor([[1, 2, 3]])
        mask = torch.tensor([[True, False, True]])
        output = layer(ids, attention_mask=mask)
        self.assertTrue(torch.equal(output[:, 1], torch.zeros(1, 8)))
        token = layer.token_embeddings(ids[:, :1]) * (8 ** 0.5)
        expected = layer.position_embeddings(token)
        self.assertTrue(torch.allclose(output[:, :1], expected))

    def test_sinusoidal_mode_and_invalid_options(self):
        layer = EmbeddingLayer(20, 8, 10, dropout=0.0, position_embedding_type="sinusoidal")
        self.assertEqual(tuple(layer(torch.tensor([[1, 2]])).shape), (1, 2, 8))
        with self.assertRaises(ValueError):
            EmbeddingLayer(20, 8, 10, position_embedding_type="rotary")
        with self.assertRaises(TypeError):
            layer(torch.tensor([[1, 2]]), attention_mask=torch.ones(1, 2))


class ModelEmbeddingIntegrationTests(unittest.TestCase):
    def test_model_selects_sinusoidal_mode(self):
        config = TransformerConfig(
            vocab_size=24, d_model=8, n_heads=2, n_layers=1,
            max_seq_len=8, dropout=0.0, position_embedding_type="sinusoidal",
        )
        model = ALVISTransformerLM(config)
        self.assertIsInstance(model.position_embeddings, SinusoidalPositionalEncoding)
        self.assertEqual(tuple(model(torch.tensor([[1, 4, 5]]))["logits"].shape), (1, 3, 24))

    def test_tied_embedding_padding_row_survives_adamw(self):
        config = TransformerConfig(vocab_size=24, d_model=8, n_heads=2, n_layers=1, max_seq_len=8, dropout=0.0)
        model = ALVISTransformerLM(config)
        ids = torch.tensor([[1, 4, 5]])
        model(ids, labels=ids)["loss"].backward()
        torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.1).step()
        self.assertTrue(torch.equal(model.token_embeddings.embedding.weight[0], torch.zeros(8)))


if __name__ == "__main__":
    unittest.main()
