# ALVIS Neural Network

This package contains the decoder-only Transformer and its reusable neural-network components.

## Embedding subsystem

The embedding subsystem composes:

1. **Token embeddings:** learned vectors for the exact tokenizer vocabulary IDs.
2. **Absolute positional encoding:** either trainable learned positions (default) or fixed sinusoidal positions.
3. **Padding handling:** PAD ID defaults to 0; its token vector is protected from gradients and padded embedding outputs are zeroed.
4. **Optional token scaling:** multiply token vectors by sqrt(model width) when explicitly enabled.
5. **Embedding dropout:** regularization applied after token and position vectors are combined.
6. **Custom position IDs:** support non-default position layouts within the configured context window.

Example:

~~~python
import torch
from alvis.brain.neural_network import EmbeddingLayer

embedding = EmbeddingLayer(
    vocab_size=32000, d_model=256, max_seq_len=512,
    pad_token_id=0, dropout=0.1, position_embedding_type="learned",
)
token_ids = torch.tensor([[1, 25, 81, 2]])
hidden_states = embedding(token_ids)
assert hidden_states.shape == (1, 4, 256)
~~~

Choose the position strategy in TransformerConfig using position_embedding_type="learned" or "sinusoidal". Learned positions remain the default to preserve existing ALVIS behavior.

RoPE is deliberately not implemented as an additive embedding mode: it rotates query/key vectors inside attention and belongs to the attention subsystem.

## Transformer architecture

The decoder-only model combines embeddings, causal multi-head self-attention, GELU feed-forward networks, pre-normalization, residual connections, a configurable block stack, final normalization, and a vocabulary projection head. The output projection may share weights with token embeddings.

## Tokenizer compatibility

Set TransformerConfig.vocab_size from the exact tokenizer used for the data and weights. Token IDs are never remapped. PAD remains ID 0, BOS ID 1, EOS ID 2, and UNK ID 3. Changing the tokenizer vocabulary or ID assignment after training starts makes existing weights incompatible.

## Forward pass and training loss

~~~python
token_ids = torch.tensor([[1, 20, 21, 22, 2]], dtype=torch.long)
result = model(token_ids, labels=token_ids)
logits = result["logits"]
loss = result["loss"]
~~~

Loss is shifted internally: position t predicts token t+1. Use -100 in labels to ignore target positions. Dataset loading, optimizers, gradient clipping, checkpointing, and training schedules belong to the Learning component.

## Generation

~~~python
prompt = torch.tensor([[1, 20, 21]], dtype=torch.long)
generated_ids = model.generate(prompt, max_new_tokens=40, eos_token_id=2)
~~~

Generation is currently greedy and intentionally basic; sampling, KV caching, streaming, and stop-sequence policies remain future generation work.

## Tests

Run from the repository root after installing PyTorch:

~~~bash
python -m unittest discover -s alvis/brain/neural_network/tests -v
~~~

The suite covers embeddings, padding behavior, gradients, position modes, validation, model integration, causal attention, loss, and generation.

## Deliberate boundaries

- Optimizers, training loops, dataset pipelines, checkpoint lifecycle, and fine-tuning belong to the Learning component.
- RoPE belongs inside attention, not the additive embedding stack.
- KV cache, flash attention, grouped-query attention, quantization, and distributed execution are separate architecture/inference enhancements.
- The model runs on CPU; accelerators are optional.
~~~