# ALVIS Neural Network

This package contains the decoder-only language model and a separate bidirectional Transformer encoder.

## Decoder language model

The GPT-style decoder uses token and positional embeddings, causal multi-head self-attention, pre-normalized residual blocks, GELU feed-forward networks, final LayerNorm, and a vocabulary projection. It predicts the next token autoregressively.

## Bidirectional encoder

`ALVISEncoder` creates contextual representations from the same tokenizer vocabulary as the decoder. Unlike decoder causal attention, encoder self-attention is **bidirectional**: every non-padding token can attend to all other non-padding tokens on both its left and right.

The encoder includes:
1. Shared token-ID and positional-embedding conventions through `EmbeddingLayer`.
2. Configurable multi-head bidirectional self-attention.
3. Padding-key masks; padded query representations are zeroed after each block.
4. Pre-normalization and residual connections.
5. GELU feed-forward networks.
6. A configurable stack of encoder blocks and final LayerNorm.
7. `last_hidden_state` for token-level representations and masked-mean `pooled_output` for sequence-level representation.

The encoder is independently configurable with `EncoderConfig`; it does not alter the decoder's `TransformerConfig` or decoder checkpoints.

### Quick start

```python
import torch
from alvis.brain.neural_network import ALVISEncoder, EncoderConfig

config = EncoderConfig(
    vocab_size=32000,
    d_model=256,
    n_heads=8,
    n_layers=6,
    d_ff=1024,
    max_seq_len=512,
    pad_token_id=0,
)
encoder = ALVISEncoder(config)
token_ids = torch.tensor([[1, 25, 81, 2]])
outputs = encoder(token_ids)
token_vectors = outputs["last_hidden_state"]
sentence_vector = outputs["pooled_output"]
```

Pass a boolean `attention_mask` with True for real tokens and False for padding. If omitted, PAD positions are inferred from `pad_token_id`. Every batch row must contain at least one real token.

## Encoder-decoder integration boundary

The encoder returns hidden representations, not vocabulary logits. A future encoder-decoder sequence-to-sequence model can consume `last_hidden_state` through decoder cross-attention. The existing GPT-style decoder is not silently changed to use cross-attention; integration requires a separately designed cross-attention decoder and training objective.

## Tests

Run all neural-network tests from the repository root:

```bash
python -m unittest discover -s alvis/brain/neural_network/tests -v
```
