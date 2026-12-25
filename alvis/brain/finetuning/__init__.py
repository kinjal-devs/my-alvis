"""Supervised fine-tuning and preference alignment tools."""
from .data import (
    validate_messages, format_conversation, encode_supervised_conversation,
    SupervisedFineTuningDataset, collate_supervised, encode_preference_pair,
    PreferencePairDataset, collate_preference_pairs,
)
from .dpo import sequence_log_probabilities, dpo_loss, DPOTrainer
from .pipeline import run_supervised_finetuning
from .alignment import (BEHAVIOR_CATEGORIES, BehavioralAlignmentDataset,
                        RefusalTrainingDataset, evaluate_refusal_behavior, evaluate_behavioral_alignment,
                        run_behavioral_alignment, run_refusal_training)

__all__ = [
    "validate_messages", "format_conversation", "encode_supervised_conversation",
    "SupervisedFineTuningDataset", "collate_supervised", "encode_preference_pair",
    "PreferencePairDataset", "collate_preference_pairs", "sequence_log_probabilities",
    "dpo_loss", "DPOTrainer", "run_supervised_finetuning", "BEHAVIOR_CATEGORIES", "BehavioralAlignmentDataset",
    "RefusalTrainingDataset", "evaluate_refusal_behavior", "evaluate_behavioral_alignment",
    "run_behavioral_alignment", "run_refusal_training",
]
