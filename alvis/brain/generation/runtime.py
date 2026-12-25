"""High-level construction and safe weight loading for inference."""
from __future__ import annotations

import torch
from ..neural_network import ALVISTransformerLM, TransformerConfig, load_weights


def load_model(
    config: TransformerConfig,
    weights_path,
    device: str | torch.device = "cpu",
    *,
    strict: bool = True,
    expected_metadata: dict | None = None,
):
    """Construct an ALVIS model, load its weights-only file, and set eval mode.

    Weight files are loaded through the neural-network module's restricted
    weights-only loader. Optional metadata checks can pin tokenizer/model IDs.
    """
    if not isinstance(config, TransformerConfig):
        raise TypeError("config must be a TransformerConfig instance.")
    model = ALVISTransformerLM(config)
    metadata = load_weights(weights_path, model, map_location=device, strict=strict)
    if expected_metadata is not None:
        if not isinstance(expected_metadata, dict):
            raise TypeError("expected_metadata must be a dictionary.")
        mismatches = {
            key: (metadata.get(key), expected)
            for key, expected in expected_metadata.items()
            if metadata.get(key) != expected
        }
        if mismatches:
            raise ValueError(f"Model metadata does not match requested configuration: {mismatches}")
    model.to(device)
    model.eval()
    return model, metadata
