from __future__ import annotations

import json
import tempfile
import unittest
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path

from alvis.intelligence.memory_integration import (
    MemoryRecord, MemoryStore, load_memory, memory_from_fact, save_memory,
)
from alvis.intelligence.reasoning import Fact


def record(content: str = "User prefers concise explanations", **kwargs) -> MemoryRecord:
    return MemoryRecord(content=content, source="explicit_user_statement", **kwargs)


class MemoryModelTests(unittest.TestCase):
    def test_defaults_to_candidate_not_retrievable(self):
        item = record()
        self.assertEqual(item.status, "candidate")
        self.assertEqual(item.importance, 50)

    def test_rejects_invalid_confidence_and_timezone(self):
        with self.assertRaises(ValueError):
            record(confidence=1.5)
        with self.assertRaises(ValueError):
            record(created_at="2026-01-01T10:00:00")

    def test_rejects_unknown_serialized_fields(self):
        with self.assertRaises(ValueError):
            MemoryRecord.from_dict({"content": "x", "source": "y", "id": "z",
                                    "created_at": record().created_at,
                                    "updated_at": record().updated_at, "unexpected": 1})


class MemoryStoreTests(unittest.TestCase):
    def setUp(self):
        self.store = MemoryStore()

    def test_requires_explicit_approval(self):
        with self.assertRaises(PermissionError):
            self.store.add(record())

    def test_sensitive_memory_requires_separate_approval(self):
        item = record(sensitive=True)
        with self.assertRaises(PermissionError):
            self.store.add(item, user_approved=True)
        self.assertEqual(self.store.add(item, user_approved=True, allow_sensitive=True).outcome, "stored")

    def test_candidate_is_not_retrieved_until_activated(self):
        item = record()
        self.store.add(item, user_approved=True)
        self.assertEqual(self.store.retrieve("concise explanations"), ())
        self.store.activate(item.id)
        self.assertEqual(len(self.store.retrieve("concise explanations")), 1)

    def test_duplicate_is_reported_without_overwrite(self):
        first = record()
        second = record(content="  USER prefers concise   explanations ")
        self.store.add(first, user_approved=True)
        result = self.store.add(second, user_approved=True)
        self.assertEqual(result.outcome, "duplicate")
        self.assertEqual(result.duplicate_id, first.id)
        self.assertEqual(len(self.store.records), 1)

    def test_conflict_is_reported_and_not_silently_resolved(self):
        first = record("User prefers concise explanations", category="preferences")
        second = record("User prefers detailed explanations", category="preferences")
        self.store.add(first, user_approved=True)
        result = self.store.add(second, user_approved=True)
        self.assertEqual(result.outcome, "conflict")
        self.assertIn(first.id, result.conflicting_ids)
        self.assertEqual(self.store.get(first.id).content, first.content)

    def test_activation_can_explicitly_supersede(self):
        old, new = record(), record("User prefers detailed explanations")
        self.store.add(old, user_approved=True)
        self.store.add(new, user_approved=True)
        self.store.activate(old.id)
        activated = self.store.activate(new.id, supersede=(old.id,))
        self.assertEqual(activated.status, "active")
        self.assertEqual(self.store.get(old.id).status, "superseded")
        self.assertEqual(activated.supersedes, (old.id,))

    def test_archive_and_delete(self):
        item = record()
        self.store.add(item, user_approved=True)
        self.store.activate(item.id)
        self.assertEqual(self.store.archive(item.id).status, "archived")
        self.assertFalse(self.store.delete("missing"))
        self.assertTrue(self.store.delete(item.id))
        self.assertIsNone(self.store.get(item.id))

    def test_expiry_excludes_record(self):
        past = (datetime.now(timezone.utc) - timedelta(days=1)).isoformat()
        item = record(expires_at=past)
        self.store.add(item, user_approved=True)
        self.store.activate(item.id)
        self.assertEqual(self.store.retrieve("concise"), ())
        self.assertEqual(self.store.get(item.id).status, "expired")

    def test_sensitive_records_are_filtered_by_default(self):
        item = record(sensitive=True)
        self.store.add(item, user_approved=True, allow_sensitive=True)
        self.store.activate(item.id)
        self.assertEqual(self.store.retrieve("concise"), ())
        self.assertEqual(len(self.store.retrieve("concise", include_sensitive=True)), 1)

    def test_relevance_uses_terms_and_importance(self):
        low = record("Python project uses tests", importance=10)
        high = record("Python project uses tests daily", importance=95)
        self.store.add(low, user_approved=True)
        self.store.add(high, user_approved=True)
        self.store.activate(low.id)
        self.store.activate(high.id)
        results = self.store.retrieve("Python project")
        self.assertEqual(results[0].record.id, high.id)
        self.assertTrue(results[0].matched_terms)

    def test_limit_validation(self):
        with self.assertRaises(ValueError):
            self.store.retrieve("anything", limit=-1)

    def test_reasoning_fact_adapter_preserves_provenance(self):
        fact = Fact("model", "supports", "symbolic reasoning", source="analysis",
                    evidence="source span", id="fact-1")
        item = memory_from_fact(fact)
        self.assertEqual(item.source, "reasoning:analysis")
        self.assertEqual(item.source_id, "fact-1")
        self.assertEqual(item.evidence, "source span")
        self.assertEqual(item.status, "candidate")


class MemoryPersistenceTests(unittest.TestCase):
    def test_round_trip(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "nested" / "memory.json"
            store = MemoryStore()
            item = record(tags=("style", "writing"), metadata={"origin": "user"})
            store.add(item, user_approved=True)
            store.activate(item.id)
            save_memory(store, path)
            loaded = load_memory(path)
            self.assertEqual(loaded.get(item.id), store.get(item.id))

    def test_rejects_unknown_schema_and_malformed_records(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "memory.json"
            path.write_text(json.dumps({"schema_version": 99, "records": []}), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_memory(path)
            path.write_text(json.dumps({"schema_version": 1, "records": [{"bad": True}]}), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_memory(path)

    def test_rejects_extra_snapshot_fields(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "memory.json"
            path.write_text(json.dumps({"schema_version": 1, "records": [], "extra": 1}), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_memory(path)


if __name__ == "__main__":
    unittest.main()
