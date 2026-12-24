"""Acceptance tests for ALVIS causal self-attention."""
import unittest
import torch
from alvis.brain.neural_network import CausalSelfAttention


class AttentionMechanismTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(31)
        self.layer = CausalSelfAttention(24, 4, dropout=0.0).eval()

    def test_output_shape_and_finite_values(self):
        output = self.layer(torch.randn(2, 7, 24))
        self.assertEqual(tuple(output.shape), (2, 7, 24))
        self.assertTrue(torch.isfinite(output).all())

    def test_future_tokens_cannot_change_past_outputs(self):
        hidden = torch.randn(2, 6, 24)
        changed = hidden.clone()
        changed[:, 3:] += 100.0
        self.assertTrue(torch.allclose(self.layer(hidden)[:, :3],
                                       self.layer(changed)[:, :3],
                                       atol=1e-6, rtol=1e-5))

    def test_padding_keys_cannot_change_valid_query_outputs(self):
        hidden = torch.randn(1, 5, 24)
        mask = torch.tensor([[True, True, True, False, False]])
        changed = hidden.clone()
        changed[:, 3:] += 100.0
        self.assertTrue(torch.allclose(self.layer(hidden, mask)[:, :3],
                                       self.layer(changed, mask)[:, :3],
                                       atol=1e-6, rtol=1e-5))

    def test_padding_query_outputs_are_zero(self):
        hidden = torch.randn(2, 5, 24)
        mask = torch.tensor([[False, False, True, True, True],
                             [True, True, True, False, False]])
        output = self.layer(hidden, mask)
        self.assertTrue(torch.equal(output[~mask], torch.zeros_like(output[~mask])))
        self.assertTrue(torch.isfinite(output).all())

    def test_left_padding_has_no_fully_masked_softmax_rows(self):
        hidden = torch.randn(1, 6, 24)
        mask = torch.tensor([[False, False, True, True, True, True]])
        output = self.layer(hidden, mask)
        self.assertTrue(torch.isfinite(output).all())
        self.assertTrue(torch.equal(output[:, :2], torch.zeros_like(output[:, :2])))

    def test_attention_supports_float64(self):
        layer = CausalSelfAttention(8, 2, dropout=0.0).double().eval()
        output = layer(torch.randn(2, 4, 8, dtype=torch.float64))
        self.assertEqual(output.dtype, torch.float64)
        self.assertTrue(torch.isfinite(output).all())

    def test_backward_gradients_are_finite(self):
        hidden = torch.randn(2, 5, 24, requires_grad=True)
        mask = torch.tensor([[True, True, True, False, False],
                             [True, True, True, True, True]])
        self.layer(hidden, mask).square().mean().backward()
        self.assertIsNotNone(hidden.grad)
        self.assertTrue(torch.isfinite(hidden.grad).all())
        for parameter in self.layer.parameters():
            self.assertIsNotNone(parameter.grad)
            self.assertTrue(torch.isfinite(parameter.grad).all())

    def test_rejects_malformed_hidden_shape(self):
        with self.assertRaises(ValueError):
            self.layer(torch.randn(2, 4, 23))

    def test_rejects_integer_hidden_states(self):
        with self.assertRaises(TypeError):
            self.layer(torch.ones(1, 3, 24, dtype=torch.long))

    def test_rejects_empty_sequence(self):
        with self.assertRaises(ValueError):
            self.layer(torch.empty(1, 0, 24))

    def test_rejects_bad_mask_shape_and_dtype(self):
        hidden = torch.randn(1, 3, 24)
        with self.assertRaises(ValueError):
            self.layer(hidden, torch.ones(1, 2, dtype=torch.bool))
        with self.assertRaises(TypeError):
            self.layer(hidden, torch.ones(1, 3, dtype=torch.int64))

    def test_rejects_all_padding_rows(self):
        with self.assertRaises(ValueError):
            self.layer(torch.randn(1, 3, 24), torch.zeros(1, 3, dtype=torch.bool))

    def test_constructor_validation(self):
        with self.assertRaises(ValueError):
            CausalSelfAttention(10, 3)
        with self.assertRaises(ValueError):
            CausalSelfAttention(8, 2, dropout=float("nan"))
        with self.assertRaises(TypeError):
            CausalSelfAttention(8, 2, bias=1)


if __name__ == "__main__":
    unittest.main()
