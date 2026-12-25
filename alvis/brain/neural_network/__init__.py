"""Transformer architecture and reusable neural-network core primitives."""
from .config import TransformerConfig
from .model import ALVISTransformerLM
from .attention import CausalSelfAttention
from .embeddings import TokenEmbedding
from .embedding_layer import EmbeddingLayer
from .positional_encoding import LearnedPositionalEncoding, SinusoidalPositionalEncoding
from .feed_forward import FeedForward
from .normalization import RMSNorm, make_layer_norm, make_rms_norm
from .output_head import LanguageModelHead
from .residual import ResidualAdd
from .transformer_block import TransformerBlock
from .encoder import ALVISEncoder, EncoderConfig, EncoderBlock, EncoderSelfAttention
from .tensor_ops import activation, matmul, softmax
from .autograd import backward, clip_grad_norm_, gradients_are_finite, zero_grad
from .parameters import freeze, named_parameters, parameter_count, trainable_parameters, unfreeze
from .serialization import load_weights, save_weights

__all__ = [
    "TransformerConfig", "ALVISTransformerLM", "CausalSelfAttention",
    "TokenEmbedding", "EmbeddingLayer", "LearnedPositionalEncoding",
    "SinusoidalPositionalEncoding", "FeedForward", "make_layer_norm",
    "RMSNorm", "make_rms_norm", "LanguageModelHead", "ResidualAdd",
    "TransformerBlock", "EncoderConfig", "EncoderSelfAttention",
    "EncoderBlock", "ALVISEncoder", "matmul", "activation", "softmax",
    "backward", "zero_grad", "gradients_are_finite", "clip_grad_norm_",
    "named_parameters", "parameter_count", "trainable_parameters",
    "freeze", "unfreeze", "save_weights", "load_weights",
]
