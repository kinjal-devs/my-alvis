import unittest

import torch

from alvis.brain.neural_network import ALVISEncoder, EncoderConfig


class EncoderArchitectureTests(unittest.TestCase):
    def make_model(self, **overrides):
        values = dict(vocab_size=48, d_model=16, n_heads=4, n_layers=2,
                      d_ff=32, max_seq_len=10, dropout=0.0)
        values.update(overrides)
        return ALVISEncoder(EncoderConfig(**values))

    def test_output_shapes_and_stack_depth(self):
        model = self.make_model()
        ids = torch.tensor([[1, 5, 6, 2], [1, 8, 9, 2]])
        result = model(ids)
        self.assertEqual(len(model.blocks), 2)
        self.assertEqual(tuple(result["last_hidden_state"].shape), (2, 4, 16))
        self.assertEqual(tuple(result["pooled_output"].shape), (2, 16))

    def test_attention_is_bidirectional(self):
        torch.manual_seed(7)
        model = self.make_model(n_layers=1).eval()
        ids = torch.tensor([[1, 5, 6, 7]])
        changed_future = torch.tensor([[1, 5, 20, 7]])
        with torch.no_grad():
            first = model(ids)["last_hidden_state"]
            second = model(changed_future)["last_hidden_state"]
        self.assertFalse(torch.allclose(first[:, 0], second[:, 0]))

    def test_padding_outputs_are_zero(self):
        model = self.make_model().eval()
        ids = torch.tensor([[1, 5, 0, 0]])
        result = model(ids)
        self.assertTrue(torch.equal(result["last_hidden_state"][:, 2:],
                                    torch.zeros_like(result["last_hidden_state"][:, 2:])))
        self.assertTrue(torch.isfinite(result["pooled_output"]).all())

    def test_explicit_mask_controls_padding(self):
        model = self.make_model()
        ids = torch.tensor([[1, 5, 6]])
        mask = torch.tensor([[True, True, False]])
        result = model(ids, attention_mask=mask)
        self.assertFalse(result["attention_mask"][0, 2])
        self.assertTrue(torch.equal(result["last_hidden_state"][0, 2],
                                    torch.zeros(16)))

    def test_all_padding_row_is_rejected(self):
        model = self.make_model()
        with self.assertRaises(ValueError):
            model(torch.tensor([[0, 0, 0]]))

    def test_invalid_token_id_is_rejected(self):
        model = self.make_model()
        with self.assertRaises(ValueError):
            model(torch.tensor([[1, 99]]))

    def test_gradient_flows_through_encoder(self):
        model = self.make_model()
        ids = torch.tensor([[1, 4, 5, 2]])
        result = model(ids)
        result["pooled_output"].sum().backward()
        self.assertIsNotNone(model.blocks[0].attention.attention.in_proj_weight.grad)

    def test_config_rejects_incompatible_head_dimensions(self):
        with self.assertRaises(ValueError):
            EncoderConfig(vocab_size=32, d_model=15, n_heads=4)


if __name__ == "__main__":
    unittest.main()
