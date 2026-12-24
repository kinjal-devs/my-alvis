# ALVIS Text Generation

This package implements batch-aware autoregressive decoding for the ALVIS
decoder-only Transformer. It is separate from the model architecture so
sampling and stopping behaviour can be tested independently.

## Quick start

\`\`\`python
import torch
from alvis.brain.generation import GenerationConfig, generate
from alvis.brain.neural_network import ALVISTransformerLM, TransformerConfig

model = ALVISTransformerLM(TransformerConfig(vocab_size=1024))
prompt = torch.tensor([[1, 42, 91]])  # BOS followed by prompt token IDs
settings = GenerationConfig(max_new_tokens=80, eos_token_id=2, temperature=0.8,
                            top_k=40, top_p=0.95, repetition_penalty=1.05, seed=7)
result = generate(model, prompt, settings)
\`\`\`

The existing `model.generate(...)` entry point remains supported and accepts
the same generation settings as keyword arguments.

## Decoding controls

- **Greedy:** `temperature=0`; selects the highest-logit token.
- **Temperature sampling:** positive temperature adjusts distribution sharpness.
- **Top-k:** limits sampling to the `k` highest-logit candidates.
- **Top-p / nucleus:** retains the smallest high-probability set reaching the
  requested cumulative probability.
- **Repetition penalty:** applies a sign-aware penalty to tokens already in
  each prompt/context.
- **EOS:** each batch row stops independently after producing its EOS token;
  finished rows receive PAD while other rows continue.
- **Seed:** uses a request-local PyTorch generator for repeatable sampling on
  the same device and software/runtime configuration.

Top-k and top-p can be combined. `attention_mask` is optional; when omitted,
PAD IDs are treated as padding. The model's previous train/eval mode is restored.
Generation runs without gradient tracking and crops model inputs to
`max_seq_len`; the returned tensor retains the original prompt.

## Current limitations

This implementation recomputes the full visible context at every decoding
step. It does **not** implement a KV cache, beam search, speculative decoding,
streaming callbacks, or constrained grammar decoding. Those require benchmarks
and dedicated correctness tests before being added.

The repository's model weights are initialized, not pretrained. This module
provides generation mechanics; useful language quality requires training on
appropriately licensed and curated data and evaluating the resulting model.
