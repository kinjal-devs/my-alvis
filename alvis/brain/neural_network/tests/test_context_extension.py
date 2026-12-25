"""Tests for safe context-window extension."""
import unittest

import torch

from alvis.brain.neural_network.config import TransformerConfig
from alvis.brain.neural_network.model import ALVISTransformerLM


class ContextExtensionTests(unittest.TestCase):
    def test_sinusoidal_model_can_extend_and_run_longer_sequences(self):
        model = ALVISTransformerLM(TransformerConfig(
            vocab_size=32, d_model=8, n_heads=2, n_layers=1,
            max_seq_len=4, dropout=0.0, position_embedding_type="sinusoidal",
        ))
        model.eval()
        model.extend_context_window(8)
        output = model(torch.tensor([[1, 2, 3, 4, 5, 6]]))
        self.assertEqual(tuple(output["logits"].shape), (1, 6, 32))
        self.assertEqual(model.config.max_seq_len, 8)

    def test_learned_positions_cannot_be_extrapolated(self):
        model = ALVISTransformerLM(TransformerConfig(
            vocab_size=32, d_model=8, n_heads=2, n_layers=1,
            max_seq_len=4, dropout=0.0, position_embedding_type="learned",
        ))
        with self.assertRaises(ValueError):
            model.extend_context_window(8)

    def test_extension_requires_a_strictly_larger_integer(self):
        model = ALVISTransformerLM(TransformerConfig(
            vocab_size=32, d_model=8, n_heads=2, n_layers=1,
            max_seq_len=4, dropout=0.0, position_embedding_type="sinusoidal",
        ))
        for value in (4, 3, True, 5.5):
            with self.subTest(value=value), self.assertRaises((TypeError, ValueError)):
                model.extend_context_window(value)


if __name__ == "__main__":
    unittest.main()
