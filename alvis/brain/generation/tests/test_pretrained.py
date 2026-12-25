"""Tests for the optional pretrained Transformers backend."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from alvis.brain.generation.config import GenerationConfig
from alvis.brain.generation.pretrained import DEFAULT_PRETRAINED_MODEL, PretrainedLLM


class FakeTokenizer:
    eos_token_id = 2
    pad_token_id = 0

    def apply_chat_template(self, messages, **kwargs):
        self.messages = messages
        self.template_kwargs = kwargs
        return {
            "input_ids": torch.tensor([[1, 5, 6]], dtype=torch.long),
            "attention_mask": torch.ones((1, 3), dtype=torch.long),
        }

    def decode(self, token_ids, skip_special_tokens=True):
        self.decoded = token_ids.tolist()
        return "  pretrained response  "


class FakeModel:
    def __init__(self):
        self.training = True
        self.generate_kwargs = None
        self.generate_inputs = None

    def eval(self):
        self.training = False
        return self

    def get_input_embeddings(self):
        return SimpleNamespace(weight=torch.nn.Parameter(torch.zeros(1)))

    def generate(self, **kwargs):
        self.generate_inputs = kwargs
        self.generate_kwargs = {k: v for k, v in kwargs.items() if k not in ("input_ids", "attention_mask")}
        return torch.tensor([[1, 5, 6, 9, 10]], dtype=torch.long)


class PretrainedBackendTests(unittest.TestCase):
    def setUp(self):
        self.model = FakeModel()
        self.tokenizer = FakeTokenizer()
        self.backend = PretrainedLLM(self.model, self.tokenizer, "test-model")

    def test_default_model_is_small_qwen3_instruct_checkpoint(self):
        self.assertEqual(DEFAULT_PRETRAINED_MODEL, "Qwen/Qwen3-0.6B")

    def test_chat_uses_model_chat_template_and_decodes_only_new_tokens(self):
        result = self.backend.chat([{"role": "user", "content": "Hello"}])
        self.assertEqual(result, "pretrained response")
        self.assertEqual(self.tokenizer.decoded, [9, 10])
        self.assertTrue(self.tokenizer.template_kwargs["add_generation_prompt"])
        self.assertFalse(self.tokenizer.template_kwargs["enable_thinking"])

    def test_generation_config_maps_to_transformers(self):
        self.backend.chat(
            [{"role": "user", "content": "Hello"}],
            GenerationConfig(max_new_tokens=17, temperature=0.7, top_k=20,
                             top_p=0.8, repetition_penalty=1.1),
        )
        self.assertEqual(self.model.generate_kwargs["max_new_tokens"], 17)
        self.assertTrue(self.model.generate_kwargs["do_sample"])
        self.assertEqual(self.model.generate_kwargs["temperature"], 0.7)
        self.assertEqual(self.model.generate_kwargs["top_k"], 20)
        self.assertEqual(self.model.generate_kwargs["top_p"], 0.8)
        self.assertEqual(self.model.generate_kwargs["repetition_penalty"], 1.1)
        self.assertEqual(self.model.generate_kwargs["eos_token_id"], 2)
        self.assertEqual(self.model.generate_kwargs["pad_token_id"], 0)

    def test_greedy_mode_does_not_pass_sampling_only_parameters(self):
        self.backend.chat([{"role": "user", "content": "Hello"}],
                          GenerationConfig(max_new_tokens=3, temperature=0.0))
        self.assertFalse(self.model.generate_kwargs["do_sample"])
        self.assertNotIn("temperature", self.model.generate_kwargs)
        self.assertNotIn("top_p", self.model.generate_kwargs)

    def test_seeded_generation_uses_local_rng_and_runs(self):
        result = self.backend.chat(
            [{"role": "user", "content": "Hello"}],
            GenerationConfig(max_new_tokens=2, seed=123),
        )
        self.assertEqual(result, "pretrained response")

    def test_generate_wraps_prompt_as_user_message(self):
        self.backend.generate("Explain attention.", system_prompt="Be concise.")
        self.assertEqual(self.tokenizer.messages[0]["role"], "system")
        self.assertEqual(self.tokenizer.messages[1]["content"], "Explain attention.")

    def test_invalid_messages_are_rejected(self):
        with self.assertRaises(ValueError):
            self.backend.chat([])
        with self.assertRaises(TypeError):
            self.backend.chat([{"role": "user", "content": 42}])

    def test_model_is_loaded_in_eval_mode(self):
        self.assertFalse(self.model.training)


if __name__ == "__main__":
    unittest.main()
