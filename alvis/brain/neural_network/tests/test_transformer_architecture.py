import unittest
import torch
from alvis.brain.neural_network import ALVISTransformerLM, TransformerConfig

class TransformerArchitectureTests(unittest.TestCase):
    def make_model(self, **overrides):
        values = dict(vocab_size=64, d_model=16, n_heads=4, n_layers=3,
                      d_ff=48, max_seq_len=12, dropout=0.0)
        values.update(overrides)
        return ALVISTransformerLM(TransformerConfig(**values))

    def test_decoder_stack_has_configured_depth_and_width(self):
        model = self.make_model()
        self.assertEqual(len(model.blocks), 3)
        self.assertEqual(model.embedding.d_model, 16)
        self.assertEqual(model.final_norm.normalized_shape, (16,))
        self.assertEqual(model.output_head.projection.out_features, 64)

    def test_residual_projections_use_depth_scaled_initialization(self):
        torch.manual_seed(19)
        model = self.make_model(initializer_range=0.04)
        expected = 0.04 / (2 * 3) ** 0.5
        for block in model.blocks:
            self.assertAlmostEqual(block.attention.output_projection.weight.std().item(),
                                   expected, delta=expected * 0.35)
            self.assertAlmostEqual(block.feed_forward.output_projection.weight.std().item(),
                                   expected, delta=expected * 0.35)

    def test_residual_scaling_can_be_disabled(self):
        model = self.make_model(scale_residual_projections=False)
        self.assertFalse(model.config.scale_residual_projections)

    def test_padding_targets_are_ignored_by_next_token_loss(self):
        torch.manual_seed(23)
        model = self.make_model(n_layers=1).eval()
        ids = torch.tensor([[1, 8, 9, 0, 0]])
        mask = torch.tensor([[True, True, True, False, False]])
        actual = model(ids, attention_mask=mask, labels=ids)["loss"]
        logits = model(ids, attention_mask=mask)["logits"]
        expected = torch.nn.functional.cross_entropy(
            logits[:, :-1].reshape(-1, 64),
            torch.tensor([8, 9, -100, -100]), ignore_index=-100)
        self.assertTrue(torch.allclose(actual, expected))

    def test_forward_returns_logits_for_every_input_position(self):
        model = self.make_model()
        ids = torch.tensor([[1, 5, 6, 7], [1, 9, 10, 11]])
        result = model(ids)
        self.assertEqual(tuple(result["logits"].shape), (2, 4, 64))
        self.assertIsNone(result["loss"])

    def test_block_rejects_malformed_hidden_state_shape(self):
        block = self.make_model().blocks[0]
        with self.assertRaises(ValueError):
            block(torch.randn(2, 5, 15))

if __name__ == "__main__":
    unittest.main()
