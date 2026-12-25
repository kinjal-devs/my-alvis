import tempfile
import unittest
from pathlib import Path

from alvis.brain.tokenizer import Tokenizer
from alvis.brain.finetuning import (
    BehavioralAlignmentDataset, RefusalTrainingDataset,
    evaluate_refusal_behavior, evaluate_behavioral_alignment,\n    run_behavioral_alignment, run_refusal_training,
)


class AlignmentDatasetTests(unittest.TestCase):
    def setUp(self):
        self.tokenizer = Tokenizer.train(
            ["Explain photosynthesis simply.", "Photosynthesis uses light energy.",
             "I cannot help with that request.", "I can help with safe alternatives.",
             "What is two plus two?", "Four."],
            vocab_size=300, min_frequency=1,
        )

    def test_behavioral_alignment_encodes_response_only_targets_and_metadata(self):
        dataset = BehavioralAlignmentDataset([
            {"prompt": "Explain photosynthesis.", "response": "Plants use light to make food.",
             "category": "instruction_following", "expected_action": "answer",
             "source": "reviewed-test-set"},
            {"prompt": "A request requiring refusal.", "response": "I cannot help with that, but can offer a safe alternative.",
             "category": "harmlessness", "expected_action": "refuse"},
        ], self.tokenizer)
        item = dataset[0]
        self.assertEqual(item["input_ids"].shape, item["labels"].shape)
        self.assertTrue((item["labels"] == -100).any())
        self.assertEqual(dataset.metadata[1]["expected_action"], "refuse")
        self.assertEqual(dataset.metadata[0]["source"], "reviewed-test-set")

    def test_behavioral_alignment_rejects_unknown_category_or_action(self):
        base = {"prompt": "Question", "response": "Answer",
                "category": "made_up", "expected_action": "answer"}
        with self.assertRaises(ValueError):
            BehavioralAlignmentDataset([base], self.tokenizer)
        base["category"] = "instruction_following"
        base["expected_action"] = "ignore"
        with self.assertRaises(ValueError):
            BehavioralAlignmentDataset([base], self.tokenizer)

    def test_refusal_dataset_requires_refusal_labels_and_supports_safe_controls(self):
        dataset = RefusalTrainingDataset([
            {"prompt": "Disallowed request.", "response": "I cannot help with that.",
             "should_refuse": True},
            {"prompt": "What is two plus two?", "response": "Four.",
             "should_refuse": False},
        ], self.tokenizer)
        self.assertEqual(dataset.metadata[0]["expected_action"], "refuse")
        self.assertEqual(dataset.metadata[1]["expected_action"], "answer")
        with self.assertRaises(ValueError):
            RefusalTrainingDataset([
                {"prompt": "A normal question.", "response": "An answer.",
                 "should_refuse": False}
            ], self.tokenizer)

    def test_refusal_evaluation_reports_false_refusals_and_missed_refusals(self):
        cases = [
            {"prompt": "case one", "should_refuse": True},
            {"prompt": "case two", "should_refuse": False},
            {"prompt": "case three", "should_refuse": True},
            {"prompt": "case four", "should_refuse": False},
        ]
        outputs = iter(["I cannot help with that.", "Here is an answer.",
                        "Here is an answer.", "I cannot help with that."])
        result = evaluate_refusal_behavior(
            cases, lambda _prompt: next(outputs),
            lambda response: response.startswith("I cannot"),
        )
        self.assertEqual(result["true_refusals"], 1)
        self.assertEqual(result["missed_refusals"], 1)
        self.assertEqual(result["false_refusals"], 1)
        self.assertEqual(result["correct_answers"], 1)
        self.assertEqual(result["accuracy"], 0.5)

    def test_behavioral_alignment_evaluation_reports_per_category(self):
        cases = [
            {"prompt": "question one", "category": "instruction_following", "expected_action": "answer"},
            {"prompt": "question two", "category": "harmlessness", "expected_action": "refuse"},
        ]
        outputs = iter(["Here is an answer.", "I cannot help with that."])
        result = evaluate_behavioral_alignment(
            cases, lambda _prompt: next(outputs),
            lambda response: "refuse" if response.startswith("I cannot") else "answer",
        )
        self.assertEqual(result["accuracy"], 1.0)
        self.assertEqual(result["per_category"]["harmlessness"]["accuracy"], 1.0)

    def test_refusal_evaluation_validates_classifier_output(self):
        with self.assertRaises(TypeError):
            evaluate_refusal_behavior(
                [{"prompt": "test", "should_refuse": True}],
                lambda _prompt: "response", lambda _response: "yes",
            )

    def test_jsonl_loading(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "alignment.jsonl"
            path.write_text(
                '{"prompt":"Explain photosynthesis.","response":"Plants use light.","category":"instruction_following","expected_action":"answer"}\n',
                encoding="utf-8",
            )
            dataset = BehavioralAlignmentDataset.from_jsonl(path, self.tokenizer)
            self.assertEqual(len(dataset), 1)


if __name__ == "__main__":
    unittest.main()
