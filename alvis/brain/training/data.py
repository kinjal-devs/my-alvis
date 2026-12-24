"""Token-stream dataset and padding-aware batch collation."""
from collections.abc import Sequence
import torch
from torch.utils.data import Dataset


class CausalLanguageModelingDataset(Dataset):
    """Non-overlapping fixed-length examples from one or more token streams.

    Each example contains input tokens; the model performs the next-token shift.
    Incomplete final chunks shorter than two tokens are discarded.
    """
    def __init__(self, token_ids: Sequence[int], sequence_length: int, stride: int | None = None):
        if isinstance(sequence_length, bool) or not isinstance(sequence_length, int) or sequence_length < 2:
            raise ValueError("sequence_length must be an integer >= 2.")
        self.sequence_length = sequence_length
        self.stride = sequence_length if stride is None else stride
        if isinstance(self.stride, bool) or not isinstance(self.stride, int) or self.stride < 1:
            raise ValueError("stride must be a positive integer.")
        self.tokens = torch.as_tensor(list(token_ids), dtype=torch.long)
        if self.tokens.ndim != 1:
            raise ValueError("token_ids must be a one-dimensional sequence.")
        if self.tokens.numel() < 2:
            raise ValueError("At least two token IDs are required.")
        self.starts = list(range(0, max(1, self.tokens.numel() - 1), self.stride))
        self.starts = [s for s in self.starts if min(self.sequence_length, self.tokens.numel() - s) >= 2]

    def __len__(self):
        return len(self.starts)

    def __getitem__(self, index):
        start = self.starts[index]
        return self.tokens[start:start + self.sequence_length]


def collate_language_modeling(examples, pad_token_id: int = 0):
    """Right-pad variable-length token examples and return model-ready tensors."""
    if not examples:
        raise ValueError("Cannot collate an empty batch.")
    if isinstance(pad_token_id, bool) or not isinstance(pad_token_id, int) or pad_token_id < 0:
        raise ValueError("pad_token_id must be a non-negative integer.")
    tensors = [torch.as_tensor(x, dtype=torch.long) for x in examples]
    if any(x.ndim != 1 or x.numel() < 2 for x in tensors):
        raise ValueError("Every example must be a 1D sequence with at least two tokens.")
    width = max(x.numel() for x in tensors)
    input_ids = torch.full((len(tensors), width), pad_token_id, dtype=torch.long)
    mask = torch.zeros((len(tensors), width), dtype=torch.bool)
    for i, x in enumerate(tensors):
        input_ids[i, :x.numel()] = x
        mask[i, :x.numel()] = True
    return {"input_ids": input_ids, "attention_mask": mask, "labels": input_ids.clone()}
