import tempfile
import unittest
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from alvis.brain.tokenizer import Tokenizer
from alvis.brain.finetuning import (
    format_conversation, encode_supervised_conversation,
    SupervisedFineTuningDataset, collate_supervised,
    PreferencePairDataset, collate_preference_pairs, dpo_loss, DPOTrainer,
)
from alvis.brain.neural_network import ALVISTransformerLM, TransformerConfig
from alvis.brain.training import TrainingConfig, Trainer


class FineTuningTests(unittest.TestCase):
    def setUp(self):
        self.tokenizer = Tokenizer.train(
            ["Please summarize this text.", "A concise and accurate summary.",
             "Explain this concept.", "This is an explanation."],
            vocab_size=300, min_frequency=1,
        )

    def test_conversation_format_and_response_only_mask(self):
        messages = [
            {"role": "system", "content": "Be accurate."},
            {"role": "user", "content": "Summarize this."},
            {"role": "assistant", "content": "A short summary."},
        ]
        self.assertIn("ASSISTANT:", format_conversation(messages))
        item = encode_supervised_conversation(messages, self.tokenizer)
        self.assertEqual(item["input_ids"][0].item(), 1)
        self.assertFalse(torch.all(item["labels"][1:-1] == -100).item())
        self.assertTrue(torch.any(item["labels"] == -100))
        self.assertEqual(item["labels"][-1].item(), 2)

    def test_invalid_conversation_is_rejected(self):
        with self.assertRaises(ValueError):
            format_conversation([{"role": "user", "content": "No assistant response"}])

    def test_sft_dataset_and_collation(self):
        dataset = SupervisedFineTuningDataset([
            {"prompt": "Summarize this.", "response": "A short summary."},
            {"messages": [
                {"role": "user", "content": "Explain this."},
                {"role": "assistant", "content": "Here is an explanation."},
            ]},
        ], self.tokenizer)
        batch = collate_supervised([dataset[0], dataset[1]])
        self.assertEqual(batch["input_ids"].shape, batch["labels"].shape)
        self.assertTrue(torch.any(batch["labels"] == -100))
        self.assertTrue(torch.all(batch["attention_mask"].sum(dim=1) > 0))

    def test_preference_pair_collation(self):
        dataset = PreferencePairDataset([
            {"prompt": "Summarize this.", "chosen": "A useful summary.",
             "rejected": "I cannot help."}
        ], self.tokenizer)
        batch = collate_preference_pairs([dataset[0]])
        self.assertEqual(batch["chosen_input_ids"].shape[0], batch["rejected_input_ids"].shape[0])
        self.assertTrue(torch.any(batch["chosen_response_mask"]))
        self.assertFalse(torch.any(batch["chosen_response_mask"] & ~batch["chosen_attention_mask"]))

    def test_dpo_loss_and_trainer(self):
        policy_chosen = torch.tensor([-1.0, -2.0], requires_grad=True)
        policy_rejected = torch.tensor([-2.0, -3.0], requires_grad=True)
        reference_chosen = torch.tensor([-1.5, -2.5])
        reference_rejected = torch.tensor([-2.5, -3.5])
        loss, metrics = dpo_loss(policy_chosen, policy_rejected, reference_chosen, reference_rejected)
        self.assertTrue(torch.isfinite(loss))
        self.assertGreaterEqual(metrics["preference_accuracy"].item(), 0.0)
        loss.backward()
        self.assertIsNotNone(policy_chosen.grad)

        config = TransformerConfig(
            vocab_size=self.tokenizer.vocab_size, d_model=16, n_heads=4,
            n_layers=1, d_ff=32, max_seq_len=128, dropout=0.0,
        )
        policy = ALVISTransformerLM(config)
        reference = ALVISTransformerLM(config)
        reference.load_state_dict(policy.state_dict())
        dataset = PreferencePairDataset([
            {"prompt": "Summarize this.", "chosen": "A useful summary.",
             "rejected": "An unhelpful answer."}
        ], self.tokenizer)
        loader = DataLoader(dataset, batch_size=1, collate_fn=collate_preference_pairs)
        optimizer = torch.optim.AdamW(policy.parameters(), lr=1e-4)
        trainer = DPOTrainer(policy, reference, optimizer, device="cpu")
        metrics = trainer.train_step(next(iter(loader)))
        self.assertTrue(torch.isfinite(torch.tensor(metrics["loss"])))
        self.assertFalse(any(parameter.requires_grad for parameter in reference.parameters()))
        evaluation = trainer.evaluate(loader)
        self.assertIn("preference_accuracy", evaluation)


if __name__ == "__main__":
    unittest.main()
