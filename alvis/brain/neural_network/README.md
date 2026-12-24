# ALVIS Neural Network — Layer 2

Layer 2 is the first complete decoder-only neural network for the ALVIS Brain. It consumes the exact integer IDs emitted by Layer 1's tokenizer and produces one vocabulary-sized logit vector per input position.

## Architecture

1. Token embeddings — learned lookup table with one vector per tokenizer ID.
2. Learned positional embeddings — add token-position information.
3. Causal multi-head self-attention — multiple heads can use earlier context, never future tokens.
4. Feed-forward network — position-wise GELU MLP.
5. Pre-normalization and residual paths — LayerNorm before each sublayer and residual addition around it.
6. Transformer stack — configurable number of decoder blocks.
7. Final normalization and output head — project hidden states to vocabulary logits.
8. Greedy generation helper — basic autoregressive smoke-test path; no KV cache yet.

The model uses learned absolute positions and a GPT-style decoder-only causal mask. The output projection can share weights with the token embedding table.

## Tokenizer compatibility

Always create TransformerConfig.vocab_size from the exact tokenizer model used for the data and weights:

    from alvis.brain.tokenizer import Tokenizer
    from alvis.brain.neural_network import ALVISTransformerLM, TransformerConfig

    tokenizer = Tokenizer.load("artifacts/alvis-tokenizer.json")
    config = TransformerConfig(
        vocab_size=tokenizer.vocab_size,
        d_model=256,
        n_heads=8,
        n_layers=6,
        max_seq_len=512,
    )
    model = ALVISTransformerLM(config)

The model does not remap IDs. PAD remains ID 0, BOS ID 1, EOS ID 2, and UNK ID 3. Changing tokenizer vocabulary or ID assignment after training starts makes existing weights incompatible.

## Install

PyTorch is the neural-network runtime dependency. Install a build appropriate for the target CPU/GPU from the official PyTorch installation selector. The tokenizer itself remains standard-library-only.

## Forward pass and training loss

    import torch

    token_ids = torch.tensor([[1, 20, 21, 22, 2]], dtype=torch.long)
    result = model(token_ids, labels=token_ids)
    logits = result["logits"]  # (batch, sequence, vocab_size)
    loss = result["loss"]      # next-token cross-entropy

Loss is shifted internally: position t predicts token t+1. Use -100 in labels to ignore target positions. The caller owns batching, optimizer selection, gradient clipping, checkpointing, and training schedules; those belong to the Learning subsystem.

## Generation

    prompt = torch.tensor([[1, 20, 21]], dtype=torch.long)
    generated_ids = model.generate(prompt, max_new_tokens=40, eos_token_id=2)

Generation is greedy and intentionally basic. It recomputes the full context each step and does not yet implement sampling, KV caching, streaming, or stop-sequence policies.

## Configuration

TransformerConfig validates vocabulary size, model width, head count, layer count, feed-forward width, maximum sequence length, dropout, normalization epsilon, and padding ID. d_model must be divisible by n_heads. The default feed-forward width is four times d_model.

Start with small dimensions for correctness tests. Model size and training data should be chosen only after the training subsystem and available runtime hardware are evaluated.

## Tests

From the repository root, after installing PyTorch:

    python -m unittest discover -s alvis/brain/neural_network/tests -v

The tests cover tensor shapes, vocabulary boundaries, padding, causal behavior, residual gradients, next-token loss, tied weights, generation, dtype movement, and integration with the actual tokenizer API.

## Deliberate boundaries

- No optimizer, training loop, dataset pipeline, or checkpoint lifecycle: these are Layer 3 (Learning).
- No retrieval, long-term memory, planning, tools, or agent orchestration: later Brain layers.
- No CUDA requirement. The same model runs on CPU; accelerator use is optional.
- No KV cache, flash attention, rotary positions, grouped-query attention, quantization, or distributed execution yet. These are future performance/architecture upgrades, not prerequisites for a correct baseline.

## Acceptance checklist

- [x] Unit tests pass on Python 3.11, 3.12, and 3.13 with CPU PyTorch in GitHub Actions.
- [x] Causal attention cannot use future-token information (verified by a future-token perturbation test).
- [x] Forward output is (batch, sequence, vocab_size).
- [x] Next-token loss backpropagates through the complete model.
- [x] Tokenizer vocabulary size and IDs integrate without remapping.
- [x] Model initialization and optimizer updates preserve the padding row; tied weights are tested.
- [x] CPU forward and greedy-generation smoke tests pass.
