"""Tests for continuous token-level batching and dynamic slot refill."""
import unittest
from types import SimpleNamespace
import torch
from torch import nn

from alvis.brain.generation import (
    ContinuousGenerationRequest, GenerationConfig, generate_continuous_batch,
)


class TinyDeterministicModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.anchor = nn.Parameter(torch.zeros(()))
        self.config = SimpleNamespace(vocab_size=8, max_seq_len=12, pad_token_id=0)

    def forward(self, input_ids, attention_mask=None, position_ids=None):
        batch, length = input_ids.shape
        logits = torch.zeros(batch, length, self.config.vocab_size, device=input_ids.device)
        # Always predicts token 2. Distinct from PAD and EOS used by tests.
        logits[..., 2] = 10
        return {"logits": logits}


class ContinuousBatchTests(unittest.TestCase):
    def test_dynamic_refill_and_per_request_limits(self):
        model = TinyDeterministicModel()
        requests = [
            ContinuousGenerationRequest("short", torch.tensor([[1]]), GenerationConfig(max_new_tokens=1)),
            ContinuousGenerationRequest("long", torch.tensor([[1, 3]]), GenerationConfig(max_new_tokens=3)),
            ContinuousGenerationRequest("later", torch.tensor([[1, 4, 5]]), GenerationConfig(max_new_tokens=2)),
        ]
        results = generate_continuous_batch(model, requests, max_batch_size=2)
        self.assertEqual(results["short"].tolist(), [[1, 2]])
        self.assertEqual(results["long"].tolist(), [[1, 3, 2, 2, 2]])
        self.assertEqual(results["later"].tolist(), [[1, 4, 5, 2, 2]])

    def test_zero_token_request_returns_prompt(self):
        model = TinyDeterministicModel()
        request = ContinuousGenerationRequest("none", torch.tensor([[1, 4]]), GenerationConfig(max_new_tokens=0))
        results = generate_continuous_batch(model, [request], max_batch_size=1)
        self.assertTrue(torch.equal(results["none"], request.input_ids))

    def test_eos_stops_only_its_request(self):
        class EosModel(TinyDeterministicModel):
            def forward(self, input_ids, attention_mask=None, position_ids=None):
                out = super().forward(input_ids, attention_mask, position_ids)
                out["logits"][..., 2] = 0
                out["logits"][..., 6] = 10
                return out
        model = EosModel()
        requests = [
            ContinuousGenerationRequest("stop", torch.tensor([[1]]), GenerationConfig(max_new_tokens=4, eos_token_id=6)),
            ContinuousGenerationRequest("keep", torch.tensor([[1, 3]]), GenerationConfig(max_new_tokens=2)),
        ]
        results = generate_continuous_batch(model, requests, max_batch_size=2)
        self.assertEqual(results["stop"].tolist(), [[1, 6]])
        self.assertEqual(results["keep"].tolist(), [[1, 3, 6, 6]])

    def test_rejects_duplicate_ids(self):
        request = ContinuousGenerationRequest("dup", torch.tensor([[1]]), GenerationConfig(max_new_tokens=1))
        with self.assertRaises(ValueError):
            generate_continuous_batch(TinyDeterministicModel(), [request, request], max_batch_size=2)


if __name__ == "__main__":
    unittest.main()
