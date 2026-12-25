# ALVIS Inference Engine

This package provides batch-aware autoregressive decoding, token streaming,
sampling controls, and safe loading of model weights.

## Load a model

Save model weights with the neural-network weights-only format, then construct
the exact architecture and load the file:

```python
from alvis.brain.neural_network import TransformerConfig, save_weights
from alvis.brain.generation import load_model, GenerationConfig, generate

config = TransformerConfig(vocab_size=tokenizer.vocab_size)
save_weights("artifacts/alvis.pt", model, metadata={
    "tokenizer_vocab_size": tokenizer.vocab_size,
    "tokenizer_format": "alvis-byte-bpe-v1",
})
model, metadata = load_model(
    config, "artifacts/alvis.pt", device="cpu",
    expected_metadata={"tokenizer_vocab_size": tokenizer.vocab_size},
)
```

The loader creates the model architecture, loads the weights-only state with
PyTorch's restricted loader, optionally verifies metadata, moves it to the
requested device, and sets evaluation mode. Keep the exact tokenizer and
architecture configuration paired with the weights.

## Generate a complete response

```python
import torch
from alvis.brain.generation import GenerationConfig, generate

prompt_ids = torch.tensor([tokenizer.encode("USER:\\nHello\\nASSISTANT:\\n", add_bos=True)])
settings = GenerationConfig(
    max_new_tokens=128, eos_token_id=2, temperature=0.8,
    top_k=40, top_p=0.95, repetition_penalty=1.05, seed=7,
)
output_ids = generate(model, prompt_ids, settings)
print(tokenizer.decode(output_ids[0].tolist(), skip_special_tokens=True))
```

## Stream tokens

`stream_generate` yields a `(batch, 1)` tensor for every decoding step.
This allows a caller to decode and display each new token without waiting for
the full sequence:

```python
from alvis.brain.generation import stream_generate

for token_batch in stream_generate(model, prompt_ids, settings):
    for token_id in token_batch[:, 0].tolist():
        print(tokenizer.decode([token_id], skip_special_tokens=True), end="", flush=True)
```

Close the iterator if the consumer stops early; the model's previous
train/eval mode is restored when the iterator is exhausted or closed.

## Decoding controls

- **Greedy:** `temperature=0`; selects the highest-logit token.
- **Temperature sampling:** positive temperature adjusts distribution sharpness.
- **Top-k:** limits sampling to the `k` highest-logit candidates.
- **Top-p / nucleus:** retains the smallest high-probability set reaching the
  requested cumulative probability.
- **Repetition penalty:** applies a sign-aware penalty to tokens already in
  each prompt/context.
- **EOS and length stopping:** each batch row stops independently after EOS;
  finished rows receive PAD while other rows continue. `max_new_tokens`
  provides the hard generation limit.
- **Seed:** uses a request-local PyTorch generator for repeatable sampling on
  the same device/runtime configuration.

Top-k and top-p can be combined. `attention_mask` is optional; when omitted,
PAD IDs are treated as padding. The model's previous train/eval mode is restored.
Generation runs without gradient tracking and crops model inputs to
`max_seq_len`; returned sequences retain the original prompt. Batch inference
is supported directly by the batch dimension.

## Limitations

This implementation recomputes the full visible context at every decoding
step. It does **not** implement a KV cache, speculative decoding, beam search,
continuous batching across independent requests, or constrained grammar
decoding. Those are generation-optimization work, not prerequisites for this
baseline inference API.

The repository's weights are not automatically pretrained. Generation
mechanics do not imply language quality; that requires real training and
evaluation.

## Acceptance criteria

- [x] Model construction and weights-only loading with metadata checks.
- [x] Token generation and autoregressive decoding.
- [x] Greedy and stochastic sampling.
- [x] Temperature, top-k, top-p, and repetition penalty.
- [x] EOS/length stopping and per-row batch completion.
- [x] Streaming token iterator.
- [x] Batch inference and regression tests.
- [ ] KV cache and further decoding acceleration (Layer 9).
