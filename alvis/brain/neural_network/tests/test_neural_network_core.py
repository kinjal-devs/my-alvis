"""Acceptance tests for the neural-network core primitives."""
import tempfile
import unittest
from pathlib import Path

import torch
from torch import nn

from alvis.brain.neural_network.autograd import (
    backward, clip_grad_norm_, gradients_are_finite, zero_grad,
)
from alvis.brain.neural_network.parameters import (
    freeze, named_parameters, parameter_count, trainable_parameters, unfreeze,
)
from alvis.brain.neural_network.serialization import load_weights, save_weights
from alvis.brain.neural_network.tensor_ops import activation, matmul, softmax
from alvis.brain.neural_network.normalization import RMSNorm, make_rms_norm


class NeuralNetworkCoreTests(unittest.TestCase):
    def test_matrix_multiplication_shapes_and_values(self):
        left = torch.tensor([[1.0, 2.0], [3.0, 4.0]], requires_grad=True)
        right = torch.tensor([[2.0, 0.0], [1.0, 2.0]], requires_grad=True)
        result = matmul(left, right)
        self.assertTrue(torch.equal(result, torch.tensor([[4.0, 4.0], [10.0, 8.0]])))
        result.sum().backward()
        self.assertIsNotNone(left.grad)
        self.assertIsNotNone(right.grad)

    def test_matrix_multiplication_supports_batched_and_vector_inputs(self):
        self.assertEqual(tuple(matmul(torch.randn(2, 3, 4), torch.randn(2, 4, 5)).shape),
                         (2, 3, 5))
        self.assertEqual(tuple(matmul(torch.randn(4), torch.randn(4, 3)).shape), (3,))

    def test_matrix_multiplication_validates_operands(self):
        with self.assertRaises(TypeError):
            matmul(torch.ones(2, 2, dtype=torch.long), torch.ones(2, 2))
        with self.assertRaises(ValueError):
            matmul(torch.ones(2, 3), torch.ones(4, 2))
        with self.assertRaises(TypeError):
            matmul(torch.ones(2, 2), torch.ones(2, 2, dtype=torch.float64))

    def test_supported_activations_are_differentiable(self):
        value = torch.tensor([-1.0, 0.0, 1.0], requires_grad=True)
        for name in ("gelu", "relu", "silu", "swish", "tanh"):
            output = activation(name, value)
            self.assertEqual(output.shape, value.shape)
            self.assertTrue(torch.isfinite(output).all())
        activation("gelu", value).sum().backward()
        self.assertIsNotNone(value.grad)

    def test_activation_rejects_unknown_name_and_integer_input(self):
        with self.assertRaises(ValueError):
            activation("mystery", torch.ones(2))
        with self.assertRaises(TypeError):
            activation("relu", torch.ones(2, dtype=torch.long))

    def test_softmax_is_normalized_and_supports_masked_entries(self):
        value = torch.tensor([[1.0, 2.0, float("-inf")]])
        probabilities = softmax(value)
        self.assertTrue(torch.allclose(probabilities.sum(-1), torch.ones(1)))
        self.assertEqual(probabilities[0, 2].item(), 0.0)

    def test_softmax_half_precision_uses_safe_accumulation(self):
        value = torch.tensor([[1000.0, 1001.0]], dtype=torch.float16)
        result = softmax(value)
        self.assertEqual(result.dtype, torch.float16)
        self.assertTrue(torch.isfinite(result).all())
        self.assertAlmostEqual(result.float().sum().item(), 1.0, places=3)

    def test_softmax_rejects_invalid_reduction_slices(self):
        for value in (torch.tensor([[float("-inf"), float("-inf")]]),
                      torch.tensor([[float("nan"), 1.0]]),
                      torch.tensor([[float("inf"), 1.0]])):
            with self.subTest(value=value), self.assertRaises(ValueError):
                softmax(value)
        with self.assertRaises(ValueError):
            softmax(torch.ones(2, 2), dim=2)

    def test_rms_norm_matches_reference_and_preserves_shape(self):
        layer = RMSNorm(4, eps=1e-6, elementwise_affine=False)
        value = torch.tensor([[1.0, 2.0, 3.0, 4.0]])
        expected = value / torch.sqrt(value.square().mean(-1, keepdim=True) + 1e-6)
        self.assertTrue(torch.allclose(layer(value), expected))
        self.assertEqual(tuple(make_rms_norm(4)(torch.randn(2, 3, 4)).shape), (2, 3, 4))

    def test_rms_norm_backpropagates_and_validates(self):
        layer = RMSNorm(4)
        value = torch.randn(2, 4, requires_grad=True)
        layer(value).square().mean().backward()
        self.assertIsNotNone(value.grad)
        self.assertIsNotNone(layer.weight.grad)
        with self.assertRaises(ValueError):
            RMSNorm(0)
        with self.assertRaises(ValueError):
            layer(torch.randn(2, 3))
        with self.assertRaises(TypeError):
            layer(torch.ones(2, 4, dtype=torch.long))

    def test_backward_requires_scalar_or_explicit_seed(self):
        value = torch.tensor([1.0, 2.0], requires_grad=True)
        with self.assertRaises(ValueError):
            backward(value.square())
        backward(value.square(), torch.ones_like(value))
        self.assertTrue(torch.equal(value.grad, torch.tensor([2.0, 4.0])))

    def test_backward_rejects_nonfinite_loss_and_bad_seed(self):
        value = torch.tensor(2.0, requires_grad=True)
        with self.assertRaises(FloatingPointError):
            backward(value * torch.tensor(float("inf")))
        with self.assertRaises(ValueError):
            backward(value.square(), torch.ones(2))

    def test_gradient_helpers_check_clip_and_clear(self):
        model = nn.Linear(3, 2)
        model(torch.ones(1, 3)).sum().backward()
        self.assertTrue(gradients_are_finite(model))
        norm = clip_grad_norm_(model, 0.1)
        self.assertTrue(torch.isfinite(norm))
        self.assertAlmostEqual(float(norm), 8.0 ** 0.5, places=5)
        clipped_norm = torch.sqrt(sum(parameter.grad.square().sum()
                                       for parameter in model.parameters()))
        self.assertLessEqual(float(clipped_norm), 0.1001)
        zero_grad(model)
        self.assertTrue(all(parameter.grad is None for parameter in model.parameters()))

    def test_parameter_management_counts_unique_and_freezes(self):
        class Tied(nn.Module):
            def __init__(self):
                super().__init__()
                self.first = nn.Linear(3, 2, bias=False)
                self.second = nn.Linear(3, 2, bias=False)
                self.second.weight = self.first.weight

        model = Tied()
        self.assertEqual(parameter_count(model), 6)
        self.assertEqual(len(list(named_parameters(model))), 1)
        freeze(model)
        self.assertEqual(parameter_count(model, trainable_only=True), 0)
        self.assertEqual(len(list(trainable_parameters(model))), 0)
        unfreeze(model)
        self.assertEqual(parameter_count(model, trainable_only=True), 6)

    def test_weights_round_trip_and_metadata(self):
        source = nn.Sequential(nn.Linear(3, 4), nn.LayerNorm(4))
        target = nn.Sequential(nn.Linear(3, 4), nn.LayerNorm(4))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "nested" / "weights.pt"
            save_weights(path, source, metadata={"step": 17, "label": "test"})
            metadata = load_weights(path, target)
        self.assertEqual(metadata, {"step": 17, "label": "test"})
        for expected, actual in zip(source.parameters(), target.parameters()):
            self.assertTrue(torch.equal(expected, actual))

    def test_weights_reject_unsupported_version(self):
        model = nn.Linear(2, 2)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bad.pt"
            torch.save({"format_version": 999, "state_dict": model.state_dict()}, path)
            with self.assertRaises(ValueError):
                load_weights(path, model)


if __name__ == "__main__":
    unittest.main()
