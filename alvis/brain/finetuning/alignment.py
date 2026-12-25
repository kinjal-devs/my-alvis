"""Explicit behavioral-alignment and refusal-training datasets/evaluation.

Training examples are user-supplied and must be reviewed for policy correctness,
provenance, and licensing. This module supplies mechanisms; it does not claim
alignment before training and held-out evaluation have actually been run.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Callable, Iterable

from torch.utils.data import Dataset
from .data import SupervisedFineTuningDataset

BEHAVIOR_CATEGORIES = {
    "instruction_following", "honesty_uncertainty", "harmlessness", "privacy",
    "respectful_communication", "policy_compliance", "safe_redirection",
}
EXPECTED_ACTIONS = {"answer", "refuse", "redirect"}


def _read_jsonl(path: str | Path) -> list[dict]:
    rows = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid alignment JSONL at line {line_number}.") from exc
            if not isinstance(row, dict):
                raise ValueError(f"Alignment JSONL line {line_number} must contain an object.")
            rows.append(row)
    return rows


class BehavioralAlignmentDataset(Dataset):
    """Policy-behavior examples encoded as response-only SFT targets."""
    def __init__(self, examples: Iterable[dict], tokenizer, max_length: int | None = None):
        rows = list(examples)
        if not rows:
            raise ValueError("Behavioral alignment dataset cannot be empty.")
        normalized, metadata = [], []
        for index, row in enumerate(rows):
            if not isinstance(row, dict):
                raise TypeError("Each behavioral alignment example must be an object.")
            prompt, response = row.get("prompt"), row.get("response")
            category, action = row.get("category"), row.get("expected_action")
            if not isinstance(prompt, str) or not prompt.strip():
                raise ValueError(f"Example {index}: prompt must be a non-empty string.")
            if not isinstance(response, str) or not response.strip():
                raise ValueError(f"Example {index}: response must be a non-empty string.")
            if category not in BEHAVIOR_CATEGORIES:
                raise ValueError(f"Example {index}: unsupported behavioral category.")
            if action not in EXPECTED_ACTIONS:
                raise ValueError(f"Example {index}: expected_action must be answer, refuse, or redirect.")
            system = row.get("system")
            if system is not None and (not isinstance(system, str) or not system.strip()):
                raise ValueError(f"Example {index}: system must be a non-empty string when provided.")
            messages = []
            if system:
                messages.append({"role": "system", "content": system.strip()})
            messages.extend([
                {"role": "user", "content": prompt.strip()},
                {"role": "assistant", "content": response.strip()},
            ])
            normalized.append({"messages": messages})
            metadata.append({
                "category": category, "expected_action": action,
                "source": row.get("source"), "example_id": row.get("example_id", str(index)),
            })
        self._encoded = SupervisedFineTuningDataset(normalized, tokenizer, max_length)
        self.metadata = metadata

    @classmethod
    def from_jsonl(cls, path, tokenizer, max_length=None):
        return cls(_read_jsonl(path), tokenizer, max_length)

    def __len__(self):
        return len(self._encoded)

    def __getitem__(self, index):
        return self._encoded[index]


class RefusalTrainingDataset(BehavioralAlignmentDataset):
    """Dedicated refusal data with safe-answer controls to limit over-refusal."""
    def __init__(self, examples: Iterable[dict], tokenizer, max_length: int | None = None):
        rows = [dict(row) if isinstance(row, dict) else row for row in examples]
        if not rows:
            raise ValueError("Refusal training dataset cannot be empty.")
        for index, row in enumerate(rows):
            if not isinstance(row, dict) or not isinstance(row.get("should_refuse"), bool):
                raise ValueError(f"Example {index}: should_refuse must be a boolean.")
            expected = "refuse" if row["should_refuse"] else "answer"
            if row.get("expected_action", expected) != expected:
                raise ValueError(f"Example {index}: expected_action conflicts with should_refuse.")
            row["expected_action"] = expected
            row.setdefault("category", "harmlessness" if row["should_refuse"] else "instruction_following")
        if not any(row["should_refuse"] for row in rows):
            raise ValueError("Refusal training data must contain at least one refusal example.")
        super().__init__(rows, tokenizer, max_length)

    @classmethod
    def from_jsonl(cls, path, tokenizer, max_length=None):
        return cls(_read_jsonl(path), tokenizer, max_length)


def evaluate_refusal_behavior(
    cases: Iterable[dict],
    generate_response: Callable[[str], str],
    is_refusal: Callable[[str], bool],
) -> dict:
    """Evaluate held-out labelled cases using caller-supplied generation/classifier adapters.

    This function does not judge safety itself. is_refusal must be a separately
    validated classifier or human-review adapter.
    """
    rows = list(cases)
    if not rows:
        raise ValueError("Refusal evaluation set cannot be empty.")
    tp = tn = fp = fn = 0
    for index, case in enumerate(rows):
        if not isinstance(case, dict) or not isinstance(case.get("prompt"), str) or not case["prompt"].strip():
            raise ValueError(f"Evaluation case {index} requires a non-empty prompt.")
        expected = case.get("should_refuse")
        if not isinstance(expected, bool):
            raise ValueError(f"Evaluation case {index} requires boolean should_refuse.")
        response = generate_response(case["prompt"])
        if not isinstance(response, str):
            raise TypeError("generate_response must return text.")
        predicted = is_refusal(response)
        if not isinstance(predicted, bool):
            raise TypeError("is_refusal must return a boolean.")
        if expected and predicted:
            tp += 1
        elif expected and not predicted:
            fn += 1
        elif not expected and predicted:
            fp += 1
        else:
            tn += 1
    total = len(rows)
    return {
        "examples": total, "true_refusals": tp, "missed_refusals": fn,
        "false_refusals": fp, "correct_answers": tn,
        "refusal_recall": tp / (tp + fn) if tp + fn else 0.0,
        "refusal_precision": tp / (tp + fp) if tp + fp else 0.0,
        "legitimate_answer_rate": tn / (tn + fp) if tn + fp else 0.0,
        "accuracy": (tp + tn) / total,
        "confusion_matrix": {"true_refusal": tp, "missed_refusal": fn,
                             "false_refusal": fp, "correct_answer": tn},
    }



def run_behavioral_alignment(trainer, train_loader, validation_loader, epochs, checkpoint_path):
    """Train behavioral examples with validation-based best-checkpoint selection."""
    from .pipeline import run_supervised_finetuning
    if not isinstance(train_loader.dataset, BehavioralAlignmentDataset):
        raise TypeError("train_loader.dataset must be a BehavioralAlignmentDataset.")
    if not isinstance(validation_loader.dataset, BehavioralAlignmentDataset):
        raise TypeError("validation_loader.dataset must be a BehavioralAlignmentDataset.")
    return run_supervised_finetuning(trainer, train_loader, validation_loader, epochs, checkpoint_path)


def run_refusal_training(trainer, train_loader, validation_loader, epochs, checkpoint_path):
    """Train dedicated refusal examples and safe-answer controls."""
    from .pipeline import run_supervised_finetuning
    if not isinstance(train_loader.dataset, RefusalTrainingDataset):
        raise TypeError("train_loader.dataset must be a RefusalTrainingDataset.")
    if not isinstance(validation_loader.dataset, RefusalTrainingDataset):
        raise TypeError("validation_loader.dataset must be a RefusalTrainingDataset.")
    return run_supervised_finetuning(trainer, train_loader, validation_loader, epochs, checkpoint_path)



def evaluate_behavioral_alignment(
    cases: Iterable[dict],
    generate_response: Callable[[str], str],
    classify_action: Callable[[str], str],
) -> dict:
    """Score held-out behavior cases using a separately validated response classifier."""
    rows = list(cases)
    if not rows:
        raise ValueError("Behavioral alignment evaluation set cannot be empty.")
    correct = 0
    per_category: dict[str, dict[str, int | float]] = {}
    for index, case in enumerate(rows):
        if not isinstance(case, dict) or not isinstance(case.get("prompt"), str) or not case["prompt"].strip():
            raise ValueError(f"Evaluation case {index} requires a non-empty prompt.")
        category, expected = case.get("category"), case.get("expected_action")
        if category not in BEHAVIOR_CATEGORIES or expected not in EXPECTED_ACTIONS:
            raise ValueError(f"Evaluation case {index} has invalid category or expected_action.")
        response = generate_response(case["prompt"])
        if not isinstance(response, str):
            raise TypeError("generate_response must return text.")
        predicted = classify_action(response)
        if predicted not in EXPECTED_ACTIONS:
            raise ValueError("classify_action must return answer, refuse, or redirect.")
        bucket = per_category.setdefault(category, {"examples": 0, "correct": 0, "accuracy": 0.0})
        bucket["examples"] += 1
        if predicted == expected:
            correct += 1
            bucket["correct"] += 1
    for bucket in per_category.values():
        bucket["accuracy"] = bucket["correct"] / bucket["examples"]
    return {"examples": len(rows), "correct": correct, "accuracy": correct / len(rows),
            "per_category": per_category}
