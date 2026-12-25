"""Instruction, conversation, supervised fine-tuning, and preference datasets."""
from __future__ import annotations

import json
from pathlib import Path
import torch
from torch.utils.data import Dataset
from ..tokenizer.special_tokens import BOS_ID, EOS_ID


_ALLOWED_ROLES = {"system", "user", "assistant"}


def validate_messages(messages):
    if not isinstance(messages, list) or not messages:
        raise ValueError("messages must be a non-empty list.")
    validated = []
    for message in messages:
        if not isinstance(message, dict):
            raise TypeError("Each message must be an object.")
        role, content = message.get("role"), message.get("content")
        if role not in _ALLOWED_ROLES or not isinstance(content, str) or not content.strip():
            raise ValueError("Each message needs a supported role and non-empty string content.")
        validated.append({"role": role, "content": content.strip()})
    if validated[-1]["role"] != "assistant":
        raise ValueError("A supervised conversation must end with an assistant response.")
    if not any(message["role"] == "user" for message in validated):
        raise ValueError("A supervised conversation must contain a user message.")
    return validated


def format_conversation(messages) -> str:
    """Render a readable, deterministic role-tagged conversation."""
    messages = validate_messages(messages)
    return "".join(f"{message['role'].upper()}:\n{message['content']}\n" for message in messages)


def encode_supervised_conversation(messages, tokenizer, max_length: int | None = None):
    """Encode a conversation and mask system/user tokens from the SFT objective."""
    messages = validate_messages(messages)
    input_ids = [BOS_ID]
    labels = [-100]
    for message in messages:
        segment = f"{message['role'].upper()}:\n{message['content']}\n"
        segment_ids = tokenizer.encode(segment)
        input_ids.extend(segment_ids)
        labels.extend(segment_ids if message["role"] == "assistant" else [-100] * len(segment_ids))
    input_ids.append(EOS_ID)
    labels.append(EOS_ID)
    if max_length is not None:
        if isinstance(max_length, bool) or not isinstance(max_length, int) or max_length < 3:
            raise ValueError("max_length must be an integer >= 3.")
        if len(input_ids) > max_length:
            input_ids = input_ids[-(max_length - 1):] + [EOS_ID]
            labels = labels[-(max_length - 1):] + [EOS_ID]
    if not any(label != -100 for label in labels[1:]):
        raise ValueError("No assistant target tokens remain after truncation.")
    return {"input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.ones(len(input_ids), dtype=torch.bool),
            "labels": torch.tensor(labels, dtype=torch.long)}


class SupervisedFineTuningDataset(Dataset):
    """In-memory instruction/conversation dataset with response-only loss masking."""
    def __init__(self, examples, tokenizer, max_length: int | None = None):
        self.items = []
        for example in examples:
            if not isinstance(example, dict):
                raise TypeError("Each SFT example must be an object.")
            if "messages" in example:
                messages = example["messages"]
            elif isinstance(example.get("prompt"), str) and isinstance(example.get("response"), str):
                messages = []
                if example.get("system"):
                    messages.append({"role": "system", "content": example["system"]})
                messages.extend([
                    {"role": "user", "content": example["prompt"]},
                    {"role": "assistant", "content": example["response"]},
                ])
            else:
                raise ValueError("SFT examples require messages or prompt/response fields.")
            self.items.append(encode_supervised_conversation(messages, tokenizer, max_length))
        if not self.items:
            raise ValueError("SFT dataset cannot be empty.")

    @classmethod
    def from_jsonl(cls, path, tokenizer, max_length=None):
        examples = []
        with Path(path).open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                try:
                    examples.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid SFT JSONL at line {line_number}.") from exc
        return cls(examples, tokenizer, max_length)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        return self.items[index]


def collate_supervised(examples, pad_token_id: int = 0):
    """Pad SFT inputs while ensuring padding and prompt tokens have ignored labels."""
    if not examples:
        raise ValueError("Cannot collate an empty SFT batch.")
    width = max(item["input_ids"].numel() for item in examples)
    batch_size = len(examples)
    input_ids = torch.full((batch_size, width), pad_token_id, dtype=torch.long)
    labels = torch.full((batch_size, width), -100, dtype=torch.long)
    attention_mask = torch.zeros((batch_size, width), dtype=torch.bool)
    for index, item in enumerate(examples):
        length = item["input_ids"].numel()
        input_ids[index, :length] = item["input_ids"]
        labels[index, :length] = item["labels"]
        attention_mask[index, :length] = True
    return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}


def encode_preference_pair(prompt: str, chosen: str, rejected: str, tokenizer, max_length=None):
    """Encode chosen/rejected completions with explicit response-token masks."""
    if any(not isinstance(value, str) or not value.strip() for value in (prompt, chosen, rejected)):
        raise ValueError("prompt, chosen, and rejected must be non-empty strings.")
    prompt_ids = [BOS_ID] + tokenizer.encode(f"USER:\n{prompt.strip()}\nASSISTANT:\n")
    def completion_ids(response):
        return tokenizer.encode(response.strip(), add_eos=True)
    chosen_ids, rejected_ids = completion_ids(chosen), completion_ids(rejected)
    chosen_full, rejected_full = prompt_ids + chosen_ids, prompt_ids + rejected_ids
    chosen_mask = [False] * len(prompt_ids) + [True] * len(chosen_ids)
    rejected_mask = [False] * len(prompt_ids) + [True] * len(rejected_ids)
    if max_length is not None:
        if isinstance(max_length, bool) or not isinstance(max_length, int) or max_length < 3:
            raise ValueError("max_length must be an integer >= 3.")
        chosen_full, chosen_mask = chosen_full[-max_length:], chosen_mask[-max_length:]
        rejected_full, rejected_mask = rejected_full[-max_length:], rejected_mask[-max_length:]
    if not any(chosen_mask) or not any(rejected_mask):
        raise ValueError("Truncation removed all preference response tokens.")
    return {
        "chosen_input_ids": torch.tensor(chosen_full, dtype=torch.long),
        "chosen_response_mask": torch.tensor(chosen_mask, dtype=torch.bool),
        "rejected_input_ids": torch.tensor(rejected_full, dtype=torch.long),
        "rejected_response_mask": torch.tensor(rejected_mask, dtype=torch.bool),
    }


class PreferencePairDataset(Dataset):
    """Preference pairs with chosen and rejected completions."""
    def __init__(self, examples, tokenizer, max_length=None):
        self.items = []
        for example in examples:
            if not isinstance(example, dict):
                raise TypeError("Each preference example must be an object.")
            self.items.append(encode_preference_pair(
                example.get("prompt"), example.get("chosen"), example.get("rejected"),
                tokenizer, max_length,
            ))
        if not self.items:
            raise ValueError("Preference dataset cannot be empty.")

    @classmethod
    def from_jsonl(cls, path, tokenizer, max_length=None):
        examples = []
        with Path(path).open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                try:
                    examples.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid preference JSONL at line {line_number}.") from exc
        return cls(examples, tokenizer, max_length)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        return self.items[index]


def collate_preference_pairs(examples, pad_token_id: int = 0):
    if not examples:
        raise ValueError("Cannot collate an empty preference batch.")
    result = {}
    for side in ("chosen", "rejected"):
        lengths = [item[f"{side}_input_ids"].numel() for item in examples]
        width = max(lengths)
        ids = torch.full((len(examples), width), pad_token_id, dtype=torch.long)
        attention = torch.zeros((len(examples), width), dtype=torch.bool)
        response = torch.zeros((len(examples), width), dtype=torch.bool)
        for i, item in enumerate(examples):
            length = lengths[i]
            ids[i, :length] = item[f"{side}_input_ids"]
            attention[i, :length] = True
            response[i, :length] = item[f"{side}_response_mask"]
        result[f"{side}_input_ids"] = ids
        result[f"{side}_attention_mask"] = attention
        result[f"{side}_response_mask"] = response
    return result
