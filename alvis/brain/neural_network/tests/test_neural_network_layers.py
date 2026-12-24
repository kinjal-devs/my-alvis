"""Acceptance tests for ALVIS reusable neural-network layers."""
import unittest

import torch

from alvis.brain.neural_network import (
    FeedForward, LanguageModelHead, ResidualAdd, TransformerBlock, make_layer_norm,
)


class NeuralNetworkLayerTests(unittest.TestCase):
    def test_feed_forward_preserves_leading_dimensions_and_hidden_width(self):
        layer = FeedForward(16, 48, dropout=0.0)
        output = layer(torch.randn(2, 5, 16))
        self.assertEqual(tuple(output.shape), (2, 5, 16))

    def test_feed_forward_supports_backpropagation(self):
        layer = FeedForward(8, 24, dropout=0.0)
        hidden = torch.randn(2, 3, 8, requires_grad=True)
        layer(hidden).square().mean().backward()
        self.assertIsNotNone(hidden.grad)
        self.assertTrue(torch.isfinite(hidden.grad).all())
        self.assertTrue(all(p.grad is not None for p in layer.parameters()))

    def test_feed_forward_rejects_bad_dimensions_and_dropout(self):
        for args in ((0, 8), (8, 0), (True, 8)):
            with self.subTest(args=args), self.assertRaises(ValueError):
                FeedForward(*args)
        for value in (-0.1, 1.0, float("nan"), float("inf"), True):
            with self.subTest(dropout=value), self.assertRaises(ValueError):
                FeedForward(8, 16, dropout=value)

    def test_feed_forward_rejects_wrong_hidden_width_and_integer_input(self):
        layer = FeedForward(8, 16)
        with self.assertRaises(ValueError):
            layer(torch.randn(2, 3, 7))
        with self.assertRaises(TypeError):
            layer(torch.ones(2, 3, 8, dtype=torch.long))

    def test_layer_norm_normalizes_last_dimension(self):
        layer = make_layer_norm(8, eps=1e-5)
        output = layer(torch.randn(2, 4, 8))
        self.assertEqual(tuple(output.shape), (2, 4, 8))
        self.assertTrue(torch.allclose(output.mean(-1), torch.zeros(2, 4), atol=1e-5))

    def test_layer_norm_can_disable_affine_parameters(self):
        layer = make_layer_norm(8, elementwise_affine=False)
        self.assertIsNone(layer.weight)
        self.assertIsNone(layer.bias)

    def test_layer_norm_rejects_invalid_configuration(self):
        with self.assertRaises(ValueError):
            make_layer_norm(0)
        for eps in (0, -1, float("nan"), float("inf"), True):
            with self.subTest(eps=eps), self.assertRaises(ValueError):
                make_layer_norm(8, eps=eps)

    def test_language_model_head_projects_to_vocabulary(self):
        head = LanguageModelHead(8, 37)
        output = head(torch.randn(2, 5, 8))
        self.assertEqual(tuple(output.shape), (2, 5, 37))

    def test_language_model_head_validates_input(self):
        head = LanguageModelHead(8, 37)
        with self.assertRaises(ValueError):
            head(torch.randn(2, 5, 7))
        with self.assertRaises(TypeError):
            head(torch.ones(2, 5, 8, dtype=torch.long))
        with self.assertRaises(ValueError):
            LanguageModelHead(8, 0)

    def test_residual_add_is_identity_for_zero_branch(self):
        residual = torch.randn(2, 3, 8)
        output = ResidualAdd()(residual, torch.zeros_like(residual))
        self.assertTrue(torch.equal(output, residual))

    def test_residual_add_propagates_gradients_to_both_branches(self):
        left = torch.randn(2, 3, 8, requires_grad=True)
        right = torch.randn(2, 3, 8, requires_grad=True)
        ResidualAdd()(left, right).sum().backward()
        self.assertTrue(torch.equal(left.grad, torch.ones_like(left)))
        self.assertTrue(torch.equal(right.grad, torch.ones_like(right)))

    def test_residual_add_rejects_incompatible_tensors(self):
        add = ResidualAdd()
        with self.assertRaises(ValueError):
            add(torch.randn(2, 3, 8), torch.randn(2, 3, 7))
        with self.assertRaises(TypeError):
            add(torch.randn(2, 3, 8), torch.ones(2, 3, 8, dtype=torch.long))

    def test_transformer_block_uses_explicit_residual_layers(self):
        block = TransformerBlock(16, 4, 48, dropout=0.0)
        hidden = torch.randn(2, 5, 16, requires_grad=True)
        output = block(hidden)
        self.assertEqual(tuple(output.shape), (2, 5, 16))
        output.mean().backward()
        self.assertIsNotNone(hidden.grad)
        self.assertTrue(torch.isfinite(hidden.grad).all())

    def test_transformer_block_rejects_non_floating_hidden_states(self):
        block = TransformerBlock(16, 4, 48)
        with self.assertRaises(TypeError):
            block(torch.ones(2, 5, 16, dtype=torch.long))


if __name__ == "__main__":
    unittest.main()
