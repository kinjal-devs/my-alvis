"""Optional Hugging Face backend for using a pretrained LLM immediately.

This adapter deliberately keeps the pretrained model's tokenizer and vocabulary
isolated from the in-development native ALVIS tokenizer/model stack.
"""
from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch

from .config import GenerationConfig

DEFAULT_PRETRAINED_MODEL = "Qwen/Qwen3-0.6B"


class PretrainedLLM:
    """Chat/text adapter around a Transformers causal language model.

    Construct with :meth:`from_pretrained` for normal use, or inject a model
    and tokenizer directly for tests and custom deployments.
    """

    def __init__(self, model: Any, tokenizer: Any, model_id: str = "injected") -> None:
        if model is None or tokenizer is None:
            raise TypeError("model and tokenizer are required.")
        self.model = model
        self.tokenizer = tokenizer
        self.model_id = model_id
        self.model.eval()

    @classmethod
    def from_pretrained(
        cls,
        model_id: str = DEFAULT_PRETRAINED_MODEL,
        *,
        device_map: str | dict | None = "auto",
        dtype: str | torch.dtype = "auto",
        local_files_only: bool = False,
        revision: str | None = None,
    ) -> "PretrainedLLM":
        """Load model weights/tokenizer from the Hugging Face Hub or local cache.

        Transformers and Accelerate are optional dependencies and imported
        only when this method is called. Remote model code is never trusted.
        """
        if not isinstance(model_id, str) or not model_id.strip():
            raise ValueError("model_id must be a non-empty string.")
        try:
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            raise ImportError(
                "The pretrained backend requires the optional dependencies. "
                "Install alvis/brain/generation/requirements-pretrained.txt."
            ) from exc

        common = {"revision": revision, "local_files_only": local_files_only}
        common = {key: value for key, value in common.items() if value is not None}
        tokenizer = AutoTokenizer.from_pretrained(model_id, **common)
        model_kwargs = dict(common)
        model_kwargs["torch_dtype"] = dtype
        if device_map is not None:
            model_kwargs["device_map"] = device_map
        model = AutoModelForCausalLM.from_pretrained(
            model_id, trust_remote_code=False, **model_kwargs
        )
        if device_map is None:
            model.to("cuda" if torch.cuda.is_available() else "cpu")
        return cls(model, tokenizer, model_id=model_id)

    @property
    def device(self) -> torch.device:
        """Return the input device used by the model."""
        try:
            return self.model.get_input_embeddings().weight.device
        except (AttributeError, StopIteration):
            try:
                return next(self.model.parameters()).device
            except (AttributeError, StopIteration):
                return torch.device("cpu")

    def _generation_kwargs(self, config: GenerationConfig) -> dict[str, Any]:
        do_sample = config.temperature > 0
        kwargs: dict[str, Any] = {
            "max_new_tokens": config.max_new_tokens,
            "do_sample": do_sample,
            "repetition_penalty": config.repetition_penalty,
        }
        if do_sample:
            kwargs["temperature"] = config.temperature
            kwargs["top_p"] = config.top_p
            if config.top_k is not None:
                kwargs["top_k"] = config.top_k
        if config.seed is not None:
            # Use a local RNG state so a request does not permanently alter the
            # caller's global random-number stream.
            devices = [self.device.index] if self.device.type == "cuda" and self.device.index is not None else []
            with torch.random.fork_rng(devices=devices):
                torch.manual_seed(config.seed)
                if self.device.type == "cuda":
                    torch.cuda.manual_seed_all(config.seed)
                return self._run_generate(kwargs)
        return kwargs

    def _run_generate(self, kwargs: dict[str, Any], inputs: dict[str, torch.Tensor]) -> torch.Tensor:
        return self.model.generate(**inputs, **kwargs)

    def chat(
        self,
        messages: Sequence[dict[str, str]],
        config: GenerationConfig | None = None,
        *,
        enable_thinking: bool = False,
    ) -> str:
        """Generate one assistant response from role/content chat messages."""
        if not isinstance(messages, Sequence) or isinstance(messages, (str, bytes)) or not messages:
            raise ValueError("messages must be a non-empty sequence of role/content mappings.")
        normalized: list[dict[str, str]] = []
        for message in messages:
            if not isinstance(message, dict):
                raise TypeError("each message must be a mapping.")
            role, content = message.get("role"), message.get("content")
            if not isinstance(role, str) or not role.strip():
                raise ValueError("each message requires a non-empty role.")
            if not isinstance(content, str):
                raise TypeError("each message content must be a string.")
            normalized.append({"role": role, "content": content})

        if not hasattr(self.tokenizer, "apply_chat_template"):
            raise TypeError("This tokenizer does not provide a chat template.")
        try:
            encoded = self.tokenizer.apply_chat_template(
                normalized,
                tokenize=True,
                add_generation_prompt=True,
                return_dict=True,
                return_tensors="pt",
                enable_thinking=enable_thinking,
            )
        except TypeError:
            # Some non-Qwen chat templates do not expose enable_thinking.
            if enable_thinking:
                raise
            encoded = self.tokenizer.apply_chat_template(
                normalized, tokenize=True, add_generation_prompt=True,
                return_dict=True, return_tensors="pt",
            )
        if isinstance(encoded, torch.Tensor):
            encoded = {"input_ids": encoded}
        if not isinstance(encoded, dict) or "input_ids" not in encoded:
            raise TypeError("chat template must return input_ids.")
        inputs = {
            key: value.to(self.device) if isinstance(value, torch.Tensor) else value
            for key, value in encoded.items()
        }
        input_length = inputs["input_ids"].shape[-1]
        config = config or GenerationConfig()
        kwargs = self._generation_kwargs(config)
        if isinstance(kwargs, torch.Tensor):
            # _generation_kwargs only returns a tensor when a seeded call has
            # already been run; chat always uses the input-aware path below.
            raise RuntimeError("Invalid generation state.")
        if config.seed is not None:
            devices = [self.device.index] if self.device.type == "cuda" and self.device.index is not None else []
            with torch.random.fork_rng(devices=devices):
                torch.manual_seed(config.seed)
                if self.device.type == "cuda":
                    torch.cuda.manual_seed_all(config.seed)
                output = self._run_generate(kwargs, inputs)
        else:
            output = self._run_generate(kwargs, inputs)
        new_tokens = output[0, input_length:]
        return self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()

    def generate(
        self,
        prompt: str,
        config: GenerationConfig | None = None,
        *,
        system_prompt: str | None = None,
    ) -> str:
        """Generate a response to plain text using the model's chat template."""
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("prompt must be a non-empty string.")
        messages: list[dict[str, str]] = []
        if system_prompt is not None:
            if not isinstance(system_prompt, str):
                raise TypeError("system_prompt must be a string or None.")
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})
        return self.chat(messages, config)
