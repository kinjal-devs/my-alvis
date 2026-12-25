# Context Management

A dependency-free subsystem for managing the active conversation context passed between intelligence components and the language model.

## Scope

This component manages **short-lived working context**: messages in the current conversation, their ordering, metadata, importance, pinned status, and selection under a model input-token budget. It is deliberately separate from **Memory Integration**, which will own longer-lived information across conversations.

## Included

- Immutable, validated message and conversation snapshot models.
- Message IDs, timezone-aware timestamps, role validation, turn grouping, JSON-safe metadata, and duplicate-ID protection.
- Conversation operations: append messages/turns, remove a message, clear, and snapshot.
- Deterministic context-window selection with pinned-message retention, latest-message retention, priority/recency ranking, chronological output, and explicit omitted-message IDs.
- Explicit overflow reporting; pinned/latest messages are not silently discarded and messages are never silently truncated.
- Token counter protocol, a clearly approximate UTF-8 fallback, and an adapter for the project's Tokenizer.
- Token-level flattening with per-message token spans, source offsets, contiguous model position IDs, and explicit newest-tail truncation.
- Versioned JSON persistence with schema validation, file-size limits, and atomic replacement. No pickle or executable serialization.

## Quick start

    from alvis.intelligence.context_management import ContextManager, tokenizer_counter, save_context, encode_context_window

    # Use the exact tokenizer belonging to the model whenever available.
    counter = tokenizer_counter(model_tokenizer)
    context = ContextManager(token_counter=counter)
    context.add_message(role="system", content="Answer accurately.", pinned=True)
    context.add_turn("What is a transformer?", "A transformer is a neural architecture.")

    window = context.build_window(token_budget=2048)
    model_input_messages = window.messages
    token_sequence = encode_context_window(window, model_tokenizer, max_tokens=2048)
    if window.overflow:
        raise ValueError("Pinned/latest context exceeds the available model budget.")

    save_context(context.snapshot(), "context.json")

## Window selection policy

1. Every pinned message is retained.
2. The latest message is retained so the current input is not silently lost.
3. Remaining messages are considered by descending priority, then recency.
4. Selected messages are returned in original chronological order.
5. If required messages alone exceed the budget, overflow=True makes the condition explicit.
6. No message is truncated. A future summarization/compression strategy must be a separate, explicit, testable policy.

The default UTF-8 counter is only a rough estimate. For real model inputs, pass tokenizer_counter() with the exact tokenizer and vocabulary used to train that model. Token cost includes a fixed four-token framing allowance per message; adapt this framing policy when the model's chat format is defined.

## Persistence and safety

Snapshots use a versioned JSON schema and validate roles, timestamps, metadata types, unique IDs, and supported fields when loading. Files are capped at 10 MiB and saved through an atomic temporary-file replacement. JSON is used instead of pickle, so loading a context file does not execute serialized code.

Context files can contain private conversation text. Applications must choose storage locations, access controls, retention periods, and encryption appropriate to their environment. This module does not provide encryption or cross-device synchronization.

## Limitations / future integration gates

- No automatic summarization: semantic compression must not be faked with truncation.
- No coreference resolution: referent interpretation belongs to Language Understanding and future reasoning improvements.
- No long-term memory, user profiling, or cross-conversation retrieval; those belong to Memory Integration and Knowledge Retrieval.
- No model-specific chat template; framing is currently a fixed allowance. `encode_context_window` encodes message content only; the caller must apply the exact chat template and special-token policy used during training.
- The default token estimator is approximate and must not be used as an exact context-window guarantee.
- The manager is in-memory and single-process; persistence is explicit, not automatic.
- Concurrent writers and distributed conversation sessions are not coordinated.

## Tests

    python -m unittest discover -s alvis/intelligence/context_management/tests -v

## Acceptance checklist

- [x] Validated typed messages and conversation snapshots.
- [x] Add/remove/clear/turn operations and immutable snapshots.
- [x] Token-budget selection with pinned/latest retention and explicit overflow.
- [x] Exact-tokenizer adapter and clearly approximate fallback.
- [x] Safe, versioned JSON save/load with atomic writes and validation.
- [x] Deterministic unit tests and Python 3.11–3.13 CI.
- [x] Token-level sequence tracking, per-message spans, and explicit token-tail truncation.
- [x] Configurable causal sliding-window attention in the decoder.
- [x] Explicit sinusoidal context extension API; learned absolute positions correctly reject extrapolation.
