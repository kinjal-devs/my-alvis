"""Normalization layer factory for Transformer blocks."""
from torch import nn

def make_layer_norm(d_model: int, eps: float = 1e-5) -> nn.LayerNorm:
    if d_model <= 0 or eps <= 0:
        raise ValueError("d_model and eps must be positive.")
    return nn.LayerNorm(d_model, eps=eps)
