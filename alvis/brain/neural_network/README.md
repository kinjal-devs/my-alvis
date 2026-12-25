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
x = ResidualAdd(x, CausalSelfAttention(LayerNorm(x)))
x = ResidualAdd(x, FeedForward(LayerNorm(x)))
~~~

The model uses a configurable initialization range. By default, attention and feed-forward residual output projections use standard deviation initializer_range / sqrt(2 * n_layers), helping control residual-branch scale as depth increases. Disable this with scale_residual_projections=False.

## Attention mechanism

Each decoder block uses fused query/key/value projections and multi-head scaled dot-product attention. The implementation uses PyTorch's scaled_dot_product_attention when available, allowing PyTorch to select an optimized backend, and retains a numerically stable math fallback for older runtimes.

Attention visibility is strictly causal: position t can only attend to positions at or before t. The optional boolean attention_mask has shape (batch, sequence); True means a real token and False means padding. Padding keys are excluded from every real query. Padding query outputs are explicitly zeroed. For left padding, a padded query receives a harmless self-only attention row before being zeroed, preventing fully masked softmax rows and NaNs. Every batch row must contain at least one real token.

Attention dropout is active only during training; residual dropout follows the module's training/evaluation mode. The mask is combined explicitly rather than relying on backend-specific causal-plus-padding mask behavior.

## Neural network layers

The reusable layer primitives are independently importable from `alvis.brain.neural_network`:

- **FeedForward** — a two-projection position-wise MLP with GELU, dropout after activation, and dropout after the output projection. It preserves all leading dimensions and maps the final dimension from `d_model` back to `d_model`.
- **make_layer_norm** — creates LayerNorm over the final hidden dimension, with validated epsilon and an option to disable affine parameters.
- **ResidualAdd** — adds a sublayer result to its residual stream after checking shape, device, dtype, and floating-point compatibility.
- **LanguageModelHead** — projects the final hidden dimension to the tokenizer vocabulary size to produce logits.
- **TransformerBlock** — composes pre-normalization, causal attention, feed-forward processing, and explicit residual additions.

The feed-forward and vocabulary-head modules require floating-point inputs with the configured final dimension. Residual addition requires both tensors to have identical shape, device, and dtype. These checks fail early with clear errors instead of allowing opaque matrix or broadcasting failures.

Example:

~~~python
from alvis.brain.neural_network import (
    FeedForward, LanguageModelHead, ResidualAdd, make_layer_norm,
)

mlp = FeedForward(d_model=256, d_ff=1024, dropout=0.1)
norm = make_layer_norm(d_model=256)
head = LanguageModelHead(d_model=256, vocab_size=32000)
residual = ResidualAdd()
~~~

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


## Bidirectional encoder

The package also provides a separately configurable bidirectional Transformer encoder. It complements, rather than replaces, the causal decoder described above.

`ALVISEncoder` uses the same tokenizer vocabulary and reusable token/position embedding stack. Its multi-head self-attention is non-causal: each valid token can attend to valid tokens on both its left and right. Padding keys are masked, padded output positions are zeroed after each block, and every batch row must contain at least one valid token.

The encoder is composed of pre-normalized residual attention and GELU feed-forward sublayers, a configurable stack depth, and final LayerNorm. It returns:

- `last_hidden_state`: contextual token vectors shaped (batch, sequence, d_model).
- `pooled_output`: masked-mean sequence vectors shaped (batch, d_model).
- `attention_mask`: the boolean validity mask used by the encoder.

### Encoder usage

~~~python
import torch
from alvis.brain.neural_network import ALVISEncoder, EncoderConfig

config = EncoderConfig(
    vocab_size=32000, d_model=256, n_heads=8,
    n_layers=6, d_ff=1024, max_seq_len=512,
    pad_token_id=0,
)
encoder = ALVISEncoder(config)
outputs = encoder(torch.tensor([[1, 25, 81, 2]]))
token_vectors = outputs["last_hidden_state"]
sequence_vector = outputs["pooled_output"]
~~~

The encoder has its own `EncoderConfig` and does not change decoder configuration or checkpoints. Its output is suitable for downstream representation tasks. Connecting it to a sequence-generating decoder requires a separately designed cross-attention decoder and training objective; that integration is not implied by adding this encoder.

## Encoder tests

Run the complete neural-network test suite from the repository root:

~~~bash
python -m unittest discover -s alvis/brain/neural_network/tests -v
~~~


## Neural-network core primitives

The package exposes a small set of reusable, differentiable primitives in addition to the Transformer architecture above.

- **Tensor operations** — `matmul` wraps batched/vector matrix multiplication with explicit floating-point, shape, device, and dtype checks. `activation` provides GELU, ReLU, SiLU/Swish, and tanh. `softmax` uses float32 accumulation for float16/bfloat16 inputs, supports masked negative-infinity entries, and rejects invalid reduction slices.
- **Attention computation** — `CausalSelfAttention` performs fused Q/K/V projections and scaled dot-product attention, using PyTorch SDPA when available and a stable fallback otherwise. The encoder has its separate bidirectional attention implementation.
- **Normalization** — `make_layer_norm` provides LayerNorm; `RMSNorm` and `make_rms_norm` provide RMS normalization over the final hidden dimension. Low-precision RMSNorm statistics are accumulated in float32.
- **Autograd / gradients** — `backward`, `zero_grad`, `gradients_are_finite`, and `clip_grad_norm_` provide validated training helpers. **The gradient engine is PyTorch Autograd**, not a separately reimplemented engine: tensor operations and model layers retain native graph tracking and reverse-mode differentiation.
- **Parameter management** — `named_parameters`, `parameter_count`, `trainable_parameters`, `freeze`, and `unfreeze` inspect and control model parameters. Tied/shared parameters are counted once.
- **Weight serialization** — `save_weights` and `load_weights` save only a model state dictionary plus restricted metadata. Writes are atomic, the format is versioned, and loading uses PyTorch's `weights_only=True` restricted unpickler. Optimizer/scheduler/RNG training checkpoints remain the responsibility of the Training subsystem.

### Core API example

~~~python
import torch
from alvis.brain.neural_network import (
    RMSNorm, activation, backward, clip_grad_norm_, matmul,
    parameter_count, save_weights, softmax, zero_grad,
)

left = torch.randn(2, 4, requires_grad=True)
right = torch.randn(4, 8, requires_grad=True)
hidden = activation("gelu", matmul(left, right))
probabilities = softmax(hidden, dim=-1)
loss = probabilities.square().mean()
backward(loss)

model = RMSNorm(8)
print("parameters:", parameter_count(model))
clip_grad_norm_(model, max_norm=1.0)
zero_grad(model)
save_weights("model-weights.pt", model, metadata={"format": "example"})
~~~

### Core acceptance tests

Run from the repository root:

~~~bash
python -m unittest discover -s alvis/brain/neural_network/tests -v
~~~

The core tests cover matrix multiplication, activation and softmax behavior, low-precision numerical handling, RMSNorm, autograd propagation and validation, gradient clipping/clearing, tied-parameter counting/freezing, and weight save/load round trips.
