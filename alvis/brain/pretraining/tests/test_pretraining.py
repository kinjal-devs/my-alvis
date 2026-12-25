import json
import tempfile
import unittest
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from alvis.brain.tokenizer import Tokenizer
from alvis.brain.pretraining import (
    CorpusDocument, filter_and_deduplicate, mix_corpora, split_documents,
    tokenize_documents, write_tokenized_jsonl, load_tokenized_stream,
    PretrainingConfig, prepare_pretraining_corpus, run_pretraining,
)
from alvis.brain.neural_network import ALVISTransformerLM, TransformerConfig
from alvis.brain.training import (
    TrainingConfig, Trainer, CausalLanguageModelingDataset, collate_language_modeling,
)


class PretrainingTests(unittest.TestCase):
    def setUp(self):
        self.tokenizer = Tokenizer.train(
            ["A small training corpus for ALVIS.", "Validation documents are kept separate.",
             "Language models predict the next token.", "A separate source adds more text."],
            vocab_size=300, min_frequency=1,
        )

    def test_filter_deduplicate_and_report(self):
        docs = [
            CorpusDocument("  A valid document with enough text.  ", "a"),
            CorpusDocument("A valid document with enough text.", "b"),
            CorpusDocument("", "a"),
            CorpusDocument("tiny", "a"),
            CorpusDocument("X" * 50, "a"),
        ]
        kept, report = filter_and_deduplicate(docs, min_chars=10, max_chars=40)
        self.assertEqual(len(kept), 1)
        self.assertEqual(report.duplicates, 1)
        self.assertEqual(report.rejected_empty, 1)
        self.assertEqual(report.rejected_too_short, 1)
        self.assertEqual(report.rejected_too_long, 1)

    def test_weighted_mix_is_deterministic_and_complete(self):
        a = [CorpusDocument(f"source A item {i}", "a") for i in range(10)]
        b = [CorpusDocument(f"source B item {i}", "b") for i in range(10)]
        one = mix_corpora({"a": a, "b": b}, {"a": 1, "b": 2}, seed=8)
        two = mix_corpora({"a": a, "b": b}, {"a": 1, "b": 2}, seed=8)
        self.assertEqual([x.text for x in one], [x.text for x in two])
        self.assertEqual(len(one), 20)
        with self.assertRaises(ValueError):
            mix_corpora({"a": a}, {"a": 0})

    def test_split_and_tokenized_persistence(self):
        docs = [CorpusDocument(f"Document number {i} has sufficient words.", "test") for i in range(8)]
        train, validation = split_documents(docs, 0.25, seed=5)
        self.assertEqual(len(validation), 2)
        self.assertFalse({d.text for d in train} & {d.text for d in validation})
        rows = tokenize_documents(train, self.tokenizer)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "train.jsonl"
            self.assertEqual(write_tokenized_jsonl(path, rows), len(rows))
            stream = load_tokenized_stream(path)
            self.assertGreater(len(stream), 2)
            self.assertEqual(stream[0], 1)  # BOS

    def test_prepare_corpus_end_to_end(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "corpus.jsonl"
            rows = [{"text": f"Corpus sample document number {i} with enough words.", "source": "public"}
                    for i in range(12)]
            source.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
            result = prepare_pretraining_corpus(
                [source], self.tokenizer, Path(directory) / "out",
                PretrainingConfig(min_chars=10, validation_fraction=0.25, seed=3, sequence_length=16),
            )
            self.assertEqual(result["train_documents"] + result["validation_documents"], 12)
            self.assertTrue(Path(result["train_path"]).exists())
            self.assertTrue(Path(result["validation_path"]).exists())

    def test_validation_loss_selects_best_checkpoint(self):
        model_config = TransformerConfig(
            vocab_size=self.tokenizer.vocab_size, d_model=16, n_heads=4,
            n_layers=1, d_ff=32, max_seq_len=8, dropout=0.0,
        )
        model = ALVISTransformerLM(model_config)
        trainer = Trainer(model, TrainingConfig(total_steps=20), device="cpu")
        tokens = list(range(4, 20))
        dataset = CausalLanguageModelingDataset(tokens, sequence_length=8)
        loader = DataLoader(dataset, batch_size=2, collate_fn=collate_language_modeling)
        with tempfile.TemporaryDirectory() as directory:
            result = run_pretraining(trainer, loader, loader, 2, Path(directory) / "best.pt")
            self.assertIsNotNone(result["best_epoch"])
            self.assertTrue(Path(result["checkpoint_path"]).exists())
            self.assertEqual(len(result["history"]), 2)


if __name__ == "__main__":
    unittest.main()
