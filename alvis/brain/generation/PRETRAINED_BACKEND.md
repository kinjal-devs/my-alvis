# Pretrained LLM backend

The project can use a ready-made pretrained language model immediately while
the native model architecture and training pipeline continue to evolve.

## Default backend

The default checkpoint is [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B),
a 0.6B-parameter instruction-tuned model with an Apache-2.0 license. It is a
small starting point, not a claim that this is the strongest available model.
The model card documents its Transformers chat-template usage and 32K native
context length.

## Install

From the repository root:

```bash
python -m pip install -r alvis/brain/generation/requirements-pretrained.txt
```

The first load downloads model files from Hugging Face and caches them locally.
Set `local_files_only=True` after downloading to prevent Hub network access.
No API key or hosted inference service is required.

## Use

```python
from alvis.brain.generation import GenerationConfig, PretrainedLLM

llm = PretrainedLLM.from_pretrained()
answer = llm.generate(
    "Explain how a transformer uses self-attention.",
    GenerationConfig(max_new_tokens=160, temperature=0.7, top_k=20, top_p=0.8),
)
print(answer)
```

For multi-turn conversations, pass role/content messages to `chat()`:

```python
answer = llm.chat([
    {"role": "system", "content": "Be clear and accurate."},
    {"role": "user", "content": "What is gradient descent?"},
])
```

A different compatible checkpoint can be selected without changing project code:

```python
llm = PretrainedLLM.from_pretrained("Qwen/Qwen3-1.7B")
```

Use `device_map="auto"` by default. Transformers/Accelerate place layers on
available hardware; CPU-only systems can run the smaller checkpoint, but
generation may be slow and still requires enough RAM. Model files require
additional disk space.

## Architecture boundary — important

This backend uses the pretrained checkpoint's **own tokenizer, vocabulary,
chat template, model architecture, and weights**. It does not pass Qwen token
IDs into the native byte-level BPE tokenizer or the in-development ALVIS
Transformer. Those vocabularies and architectures are incompatible.

The adapter presents a stable text/chat interface to the rest of the project.
The native model, tokenizer, pretraining, fine-tuning and evaluation systems
remain available as a separate backend. The pretrained model is a temporary
capability bridge, not a replacement for the model being built here.

## Security and limitations

- Model code loading is explicitly disabled (`trust_remote_code=False`).
- Prefer checkpoints with safetensors weights; Transformers supports safe
  loading and documents `from_pretrained` for this workflow.
- Review the checkpoint license and model card before selecting another model.
- This is local inference after download; no prompts are sent to an inference
  provider by this adapter.
- The adapter is text/chat only. It does not yet expose tool calling, vision,
  audio, streaming tokens, or the native training pipeline.
- The default checkpoint is small and will not match larger models' capability.
