import tempfile
import unittest
from pathlib import Path
import torch
from torch.utils.data import DataLoader

from alvis.brain.neural_network import ALVISTransformerLM, TransformerConfig
from alvis.brain.training import (
    TrainingConfig, CausalLanguageModelingDataset, collate_language_modeling,
    Trainer, save_checkpoint, load_checkpoint,
)


class TrainingTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.model_config = TransformerConfig(
            vocab_size=32, d_model=16, n_heads=4, n_layers=1,
            d_ff=32, max_seq_len=8, dropout=0.0, pad_token_id=0,
        )
        self.training_config = TrainingConfig(
            learning_rate=1e-3, batch_size=2, total_steps=10,
            warmup_steps=2, gradient_accumulation_steps=2,
        )

    def _loader(self):
        dataset = CausalLanguageModelingDataset([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], 4)
        return DataLoader(dataset, batch_size=2, collate_fn=collate_language_modeling)

    def test_dataset_chunks_and_collates(self):
        dataset = CausalLanguageModelingDataset(list(range(1, 12)), 4, stride=3)
        self.assertGreater(len(dataset), 0)
        batch = collate_language_modeling([dataset[0], dataset[-1]], pad_token_id=0)
        self.assertEqual(batch["input_ids"].shape[0], 2)
        self.assertEqual(batch["attention_mask"].dtype, torch.bool)
        self.assertEqual(batch["labels"].shape, batch["input_ids"].shape)

    def test_invalid_data_and_config_are_rejected(self):
        with self.assertRaises(ValueError):
            CausalLanguageModelingDataset([1], 4)
        with self.assertRaises(ValueError):
            collate_language_modeling([])
        with self.assertRaises(ValueError):
            TrainingConfig(warmup_steps=10, total_steps=10)
        with self.assertRaises(ValueError):
            TrainingConfig(min_learning_rate_ratio=float("nan"))
        with self.assertRaises(ValueError):
            TrainingConfig(betas=(0.9, float("inf")))
        with self.assertRaises(ValueError):
            TrainingConfig(precision="int8")

    def test_train_and_evaluate(self):
        model = ALVISTransformerLM(self.model_config)
        trainer = Trainer(model, self.training_config, device="cpu")
        metrics = trainer.train_epoch(self._loader())
        self.assertTrue(torch.isfinite(torch.tensor(metrics["loss"])))
        self.assertGreater(trainer.state.step, 0)
        model.train()
        evaluated = trainer.evaluate(self._loader())
        self.assertTrue(torch.isfinite(torch.tensor(evaluated["perplexity"])))
        self.assertTrue(model.training)

    def test_fp16_is_rejected_on_cpu(self):
        model = ALVISTransformerLM(self.model_config)
        with self.assertRaises(ValueError):
            Trainer(model, TrainingConfig(total_steps=10, precision="fp16"), device="cpu")

    def test_checkpoint_round_trip_restores_training_state(self):
        model = ALVISTransformerLM(self.model_config)
        trainer = Trainer(model, self.training_config, device="cpu")
        trainer.train_epoch(self._loader())
        trainer.state.examples_seen = 12
        expected = {k: v.detach().clone() for k, v in model.state_dict().items()}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "latest.pt"
            save_checkpoint(
                path, model, trainer.optimizer, trainer.scheduler,
                trainer.state.step, self.training_config, scaler=trainer.scaler,
                training_state={"examples_seen": trainer.state.examples_seen},
            )
            restored = ALVISTransformerLM(self.model_config)
            restored_trainer = Trainer(restored, self.training_config, device="cpu")
            metadata = load_checkpoint(
                path, restored, restored_trainer.optimizer, restored_trainer.scheduler,
                restore_rng=False, scaler=restored_trainer.scaler,
            )
            self.assertEqual(metadata["step"], trainer.state.step)
            self.assertEqual(metadata["training_state"]["examples_seen"], 12)
            for key, value in restored.state_dict().items():
                self.assertTrue(torch.equal(value, expected[key]))


if __name__ == "__main__":
    unittest.main()
