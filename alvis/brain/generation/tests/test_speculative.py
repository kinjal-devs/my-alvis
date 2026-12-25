"""Tests for speculative decoding correctness and API validation."""
import unittest
from types import SimpleNamespace
import torch
from torch import nn

from alvis.brain.generation import GenerationConfig, speculative_generate


class ConstantModel(nn.Module):
    def __init__(self, token, vocab=12):
        super().__init__()
        self.config = SimpleNamespace(vocab_size=vocab, max_seq_len=32, pad_token_id=0)
        self.anchor = nn.Parameter(torch.zeros(()))
        self.token = token

    def forward(self, input_ids):
        logits = torch.zeros(input_ids.shape[0], input_ids.shape[1], self.config.vocab_size, device=input_ids.device)
        logits[..., self.token] = 8.0
        return {"logits": logits}


class SpeculativeDecodingTests(unittest.TestCase):
    def test_matching_draft_proposals_are_accepted_and_bonus_added(self):
        target, draft = ConstantModel(3), ConstantModel(3)
        result = speculative_generate(target, draft, torch.tensor([[1, 4]]),
                                      GenerationConfig(max_new_tokens=5), draft_steps=3)
        self.assertTrue(torch.equal(result, torch.tensor([[1, 4, 3, 3, 3, 3, 3]])))

    def test_rejected_draft_is_corrected_to_target_token(self):
        target, draft = ConstantModel(3), ConstantModel(2)
        result = speculative_generate(target, draft, torch.tensor([[1]]),
                                      GenerationConfig(max_new_tokens=4), draft_steps=3)
        self.assertTrue(torch.equal(result, torch.tensor([[1, 3, 3, 3, 3]])))

    def test_restores_model_training_modes(self):
        target, draft = ConstantModel(3), ConstantModel(3)
        target.train()
        draft.train()
        speculative_generate(target, draft, torch.tensor([[1]]),
                             GenerationConfig(max_new_tokens=2), draft_steps=2)
        self.assertTrue(target.training)
        self.assertTrue(draft.training)

    def test_rejects_multi_row_batch(self):
        with self.assertRaises(ValueError):
            speculative_generate(ConstantModel(3), ConstantModel(3),
                                 torch.tensor([[1], [2]]), draft_steps=2)

    def test_rejects_mismatched_vocabularies(self):
        with self.assertRaises(ValueError):
            speculative_generate(ConstantModel(3, 12), ConstantModel(3, 10),
                                 torch.tensor([[1]]), draft_steps=2)


if __name__ == "__main__":
    unittest.main()
