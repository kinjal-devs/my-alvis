"""Tests for ALVIS generation controls and decoding behaviour."""
import unittest
from types import SimpleNamespace
import torch
from torch import nn
from alvis.brain.generation import GenerationConfig, apply_repetition_penalty, filter_logits, generate, select_next_token

class FixedLogitModel(nn.Module):
    def __init__(self, vocab_size=8, next_token=3, eos_token_id=None):
        super().__init__()
        self.config = SimpleNamespace(vocab_size=vocab_size, max_seq_len=4, pad_token_id=0)
        self.anchor = nn.Parameter(torch.zeros(()))
        self.next_token, self.eos_token_id, self.calls = next_token, eos_token_id, 0
    def forward(self, input_ids, attention_mask=None, position_ids=None):
        self.calls += 1
        logits = torch.zeros(input_ids.shape[0], input_ids.shape[1], self.config.vocab_size, device=input_ids.device)
        logits[..., self.next_token] = 10.0
        if self.eos_token_id is not None:
            logits[..., self.eos_token_id] = 20.0
        return {"logits": logits}

class GenerationConfigTests(unittest.TestCase):
    def test_rejects_invalid_values(self):
        cases = ({"max_new_tokens": -1}, {"temperature": -0.1}, {"temperature": float("nan")}, {"top_k": 0}, {"top_p": 0.0}, {"top_p": 1.1}, {"repetition_penalty": 0.9}, {"seed": True})
        for kwargs in cases:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                GenerationConfig(**kwargs)

class SamplingTests(unittest.TestCase):
    def test_greedy_is_argmax(self):
        self.assertEqual(select_next_token(torch.tensor([[1.0, 3.0, 2.0]])).item(), 1)
    def test_seeded_sampling_is_reproducible(self):
        logits = torch.tensor([[0.0, 1.0, 2.0, 3.0]])
        a = select_next_token(logits, temperature=0.8, generator=torch.Generator().manual_seed(42))
        b = select_next_token(logits, temperature=0.8, generator=torch.Generator().manual_seed(42))
        self.assertTrue(torch.equal(a, b))
    def test_top_k_keeps_k_candidates(self):
        result = filter_logits(torch.tensor([[4.0, 3.0, 2.0, 1.0]]), top_k=2)
        self.assertEqual(torch.isfinite(result).sum().item(), 2)
    def test_top_p_keeps_highest_probability_candidate(self):
        result = filter_logits(torch.tensor([[8.0, 1.0, 0.0]]), top_p=0.5)
        self.assertEqual(torch.isfinite(result).sum().item(), 1)
    def test_repetition_penalty_is_sign_aware(self):
        result = apply_repetition_penalty(torch.tensor([[2.0, -2.0, 1.0]]), torch.tensor([[0, 1]]), 2.0)
        self.assertTrue(torch.equal(result, torch.tensor([[1.0, -4.0, 1.0]])))

class GenerationTests(unittest.TestCase):
    def test_greedy_generation(self):
        result = generate(FixedLogitModel(), torch.tensor([[1, 2]]), GenerationConfig(max_new_tokens=3))
        self.assertTrue(torch.equal(result, torch.tensor([[1, 2, 3, 3, 3]])))
    def test_eos_stops_generation(self):
        result = generate(FixedLogitModel(next_token=3, eos_token_id=2), torch.tensor([[1]]), GenerationConfig(max_new_tokens=5, eos_token_id=2))
        self.assertTrue(torch.equal(result, torch.tensor([[1, 2]])))
    def test_batch_rows_stop_independently(self):
        class RowModel(FixedLogitModel):
            def forward(self, input_ids, attention_mask=None, position_ids=None):
                logits = super().forward(input_ids, attention_mask, position_ids)["logits"]
                logits[0, :, 2] = 20.0
                logits[1, :, 3] = 20.0
                return {"logits": logits}
        result = generate(RowModel(), torch.tensor([[1], [1]]), GenerationConfig(max_new_tokens=3, eos_token_id=2))
        self.assertEqual(result[0, 1].item(), 2)
        self.assertEqual(result[0, -1].item(), 0)  # finished rows are PAD-filled
        self.assertEqual(result[1, -1].item(), 3)
        self.assertEqual(result[1, -2].item(), 3)
    def test_zero_tokens_and_training_mode_restoration(self):
        model = FixedLogitModel()
        model.train()
        prompt = torch.tensor([[1, 2]])
        self.assertTrue(torch.equal(generate(model, prompt, GenerationConfig(max_new_tokens=0)), prompt))
        self.assertTrue(model.training)
    def test_context_is_cropped(self):
        model = FixedLogitModel()
        generate(model, torch.tensor([[1, 2, 3, 4, 5]]), GenerationConfig(max_new_tokens=1))
        self.assertEqual(model.calls, 1)

    def test_right_padded_prompts_use_last_real_token(self):
        model = FixedLogitModel(next_token=5)
        prompt = torch.tensor([[1, 2, 0], [1, 0, 0]])
        mask = torch.tensor([[True, True, False], [True, False, False]])
        result = generate(model, prompt, GenerationConfig(max_new_tokens=1), attention_mask=mask)
        self.assertTrue(torch.equal(result[:, -1], torch.tensor([5, 5])))

    def test_real_transformer_generate_entry_point(self):
        from alvis.brain.neural_network import ALVISTransformerLM, TransformerConfig
        model = ALVISTransformerLM(TransformerConfig(
            vocab_size=16, d_model=8, n_heads=2, n_layers=1,
            d_ff=16, max_seq_len=8, dropout=0.0, pad_token_id=0,
        ))
        result = model.generate(torch.tensor([[1, 4]]), max_new_tokens=2, seed=11)
        self.assertEqual(tuple(result.shape), (1, 4))
        self.assertTrue(torch.all((result >= 0) & (result < 16)))

    def test_rejects_empty_prompt_row(self):
        with self.assertRaises(ValueError):
            generate(FixedLogitModel(), torch.tensor([[0, 0]]), GenerationConfig(max_new_tokens=1))

if __name__ == "__main__":
    unittest.main()
