# ALVIS Neural Network

This package contains the decoder-only Transformer and its reusable neural-network components.

## Embedding subsystem

The embedding subsystem composes token lookup, learned or fixed sinusoidal absolute positions, optional token scaling, padding-aware zeroing, and dropout. PAD defaults to ID 0. RoPE is not an additive embedding mode; it rotates query/key vectors inside attention.

## Transformer architecture

ALVIS uses a GPT-style **decoder-only Transformer**:

1. Token and positional embeddings.
2. A configurable stack of pre-normalized decoder blocks.
3. Causal multi-head self-attention in each block.
4. A position-wise GELU feed-forward network in each block.
5. Residual connections around attention and feed-forward sublayers.
6. Final LayerNorm.
7. Vocabulary projection, optionally tied to the token embedding matrix.

The pre-norm block is:

~~~text
x = x + CausalSelfAttention(LayerNorm(x))
x = x + FeedForward(LayerNorm(x))
~~~

The model uses a configurable initialization range. By default, attention and feed-forward residual output projections use standard deviation initializer_range / sqrt(2 * n_layers), helping control residual-branch scale as depth increases. Disable this with scale_residual_projections=False.

## Attention mechanism

Each decoder block uses fused query/key/value projections and multi-head scaled dot-product attention. The implementation uses PyTorch's scaled_dot_product_attention when available, allowing PyTorch to select an optimized backend, and retains a numerically stable math fallback for older runtimes.

Attention visibility is strictly causal: position t can only attend to positions at or before t. The optional boolean attention_mask has shape (batch, sequence); True means a real token and False means padding. Padding keys are excluded from every real query. Padding query outputs are explicitly zeroed. For left padding, a padded query receives a harmless self-only attention row before being zeroed, preventing fully masked softmax rows and NaNs. Every batch row must contain at least one real token.

Attention dropout is active only during training; residual dropout follows the module's training/evaluation mode. The mask is combined explicitly rather than relying on backend-specific causal-plus-padding mask behavior.

## Model usage

~~~python
from alvis.brain.neural_network import ALVISTransformerLM, TransformerConfig

config = TransformerConfig(
    vocab_size=32000,
    d_model=256,
    n_heads=8,
    n_layers=6,
    d_ff=1024,
    max_seq_len=512,
    dropout=0.1,
    tie_word_embeddings=True,
)
model = ALVISTransformerLM(config)
~~~

d_model must be divisible by n_heads. The model validates token IDs, input and mask shapes, sequence length, and batch rows with no valid tokens. If the model's attention_mask is omitted, PAD positions are inferred from pad_token_id.

The forward pass returns logits shaped (batch, sequence, vocab_size) and optional next-token loss. Loss is shifted internally so position t predicts token t+1. Padded target positions are excluded, and -100 labels can be used for additional ignored positions.

## Generation

model.generate(prompt_ids, max_new_tokens=..., eos_token_id=...) provides a basic greedy autoregressive baseline. Sampling, KV caching, streaming, and advanced stopping policies belong to the Text Generation component.

## Learning boundary

This component defines the model architecture and differentiable forward/loss path. Dataset pipelines, optimizers, gradient accumulation, clipping, schedulers, checkpoint lifecycle, and fine-tuning orchestration belong to Training and Fine-tuning.

## Tests

From the repository root:

~~~bash
python -m unittest discover -s alvis/brain/neural_network/tests -v
~~~

The neural-network workflow runs tokenizer and model tests on supported Python versions with CPU PyTorch.
