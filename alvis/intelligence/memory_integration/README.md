# Memory Integration

Persistent semantic memory for the general-purpose language model. This subsystem is deliberately separate from [Context Management](../context_management/README.md): context management tracks transient conversation messages and token windows; memory integration stores explicitly approved, durable semantic records.

## Capabilities

- Typed records with stable IDs, timestamps, categories, tags, importance, confidence, expiry, and source provenance.
- Explicit approval is required for every write. Sensitive records require a second explicit opt-in.
- New records begin as `candidate`; only activated records are returned by retrieval.
- Exact normalized duplicates are reported without overwriting existing data.
- Potential conflicts are reported with IDs; the store never chooses a winner automatically.
- Explicit activation can supersede selected records; archive and permanent delete operations are available.
- Expiry is enforced during retrieval and records transition to `expired`.
- Deterministic lexical relevance ranking combines query overlap, importance, confidence, and recency.
- Versioned JSON persistence uses atomic replacement, strict validation, a 10 MiB file cap, and a 10,000-record cap.
- A small adapter imports a reasoning fact while preserving its source, ID, and evidence.

## Basic use

```python
from alvis.intelligence.memory_integration import MemoryRecord, MemoryStore, save_memory, load_memory

store = MemoryStore()
candidate = MemoryRecord(
    content="The user prefers concise explanations",
    source="explicit_user_statement",
    category="preference",
    tags=("communication",),
    importance=80,
)
result = store.add(candidate, user_approved=True)
if result.outcome == "stored":
    store.activate(candidate.id)

matches = store.retrieve("explanation style")
save_memory(store, "data/memory.json")
restored = load_memory("data/memory.json")
```

## Privacy and lifecycle

The library never ingests conversation transcripts automatically. Callers must obtain clear approval before calling `add(..., user_approved=True)`. Sensitive content is rejected unless `allow_sensitive=True` is separately supplied. Retrieval excludes sensitive records by default. `delete(id)` removes the record from the in-memory store; persist the store afterward to make the deletion durable on disk.

Records should only be created from information the user intends to retain. Do not store credentials, authentication secrets, or other highly sensitive data. Applications should provide clear review, export, and deletion controls around this API.

## Boundaries and limitations

This is a deterministic storage/retrieval baseline, not learned memory or semantic embedding search. Lexical overlap can miss paraphrases and may surface irrelevant matches. Conflict detection is heuristic and only raises a review signal; it does not establish that two statements are contradictory. Persistence is a local JSON adapter, not encrypted storage, multi-process transactional storage, or cloud synchronization. Callers are responsible for access control and for persisting mutations after lifecycle operations.
