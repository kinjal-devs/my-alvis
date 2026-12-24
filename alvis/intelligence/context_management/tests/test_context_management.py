"""Tests for transient conversation context management."""
from __future__ import annotations
import json
import tempfile
import unittest
from pathlib import Path
from alvis.intelligence.context_management import (
    ContextManager, ContextMessage, ConversationContext, estimate_utf8_tokens,
    load_context, save_context, tokenizer_counter,
)

class ContextModelTests(unittest.TestCase):
    def test_rejects_invalid_roles_and_priorities(self):
        with self.assertRaises(ValueError):
            ContextMessage(role="customer", content="hi")
        with self.assertRaises(ValueError):
            ContextMessage(role="user", content="hi", priority=101)

    def test_requires_timezone_aware_timestamp(self):
        with self.assertRaises(ValueError):
            ContextMessage(role="user", content="hi", created_at="2026-01-01T10:00:00")

    def test_metadata_must_be_json_compatible(self):
        with self.assertRaises(TypeError):
            ContextMessage(role="user", content="hi", metadata={"bad": object()})

    def test_duplicate_message_ids_rejected_in_snapshot(self):
        message = ContextMessage(role="user", content="one", id="same")
        with self.assertRaises(ValueError):
            ConversationContext("conversation", (message, message))

    def test_snapshot_timestamps_must_be_timezone_aware(self):
        with self.assertRaises(ValueError):
            ConversationContext("conversation", created_at="2026-01-01T10:00:00")

    def test_empty_conversation_id_is_rejected(self):
        with self.assertRaises(ValueError):
            ContextManager("")

class ContextManagerTests(unittest.TestCase):
    def test_add_turn_preserves_order_and_turn_index(self):
        manager = ContextManager("chat")
        user, assistant = manager.add_turn("hello", "hi", turn_index=3)
        self.assertEqual([m.role for m in manager.messages], ["user", "assistant"])
        self.assertEqual(user.turn_index, 3)
        self.assertEqual(assistant.turn_index, 3)

    def test_duplicate_ids_rejected(self):
        manager = ContextManager("chat")
        message = ContextMessage(role="user", content="hello", id="x")
        manager.add_message(message)
        with self.assertRaises(ValueError):
            manager.add_message(message)

    def test_remove_and_clear(self):
        manager = ContextManager("chat")
        message = manager.add_message(role="user", content="hello")
        self.assertTrue(manager.remove_message(message.id))
        self.assertFalse(manager.remove_message(message.id))
        manager.add_message(role="user", content="again")
        manager.clear()
        self.assertEqual(manager.message_count, 0)

    def test_requires_message_or_role_and_content(self):
        with self.assertRaises(ValueError):
            ContextManager().add_message(role="user")

    def test_rejects_mixed_message_and_fields(self):
        with self.assertRaises(ValueError):
            ContextManager().add_message(ContextMessage(role="user", content="x"), pinned=True)

    def test_window_keeps_latest_and_chronological_order(self):
        manager = ContextManager("chat", token_counter=lambda text: len(text))
        manager.add_message(role="user", content="old")
        manager.add_message(role="assistant", content="middle")
        manager.add_message(role="user", content="latest")
        window = manager.build_window(100)
        self.assertEqual(window.contents, ("old", "middle", "latest"))

    def test_window_prioritizes_pinned_context(self):
        manager = ContextManager("chat", token_counter=lambda text: len(text))
        pinned = manager.add_message(role="system", content="pin", pinned=True)
        manager.add_message(role="assistant", content="ordinary")
        manager.add_message(role="user", content="last")
        window = manager.build_window(16)
        self.assertIn(pinned, window.messages)

    def test_window_reports_overflow_instead_of_dropping_pinned(self):
        manager = ContextManager("chat", token_counter=lambda text: len(text))
        manager.add_message(role="system", content="very long pinned", pinned=True)
        manager.add_message(role="user", content="latest")
        window = manager.build_window(1)
        self.assertTrue(window.overflow)
        self.assertEqual(len(window.messages), 2)

    def test_window_reports_omitted_ids(self):
        manager = ContextManager("chat", token_counter=lambda text: len(text))
        first = manager.add_message(role="user", content="first")
        manager.add_message(role="assistant", content="second")
        manager.add_message(role="user", content="third")
        window = manager.build_window(15)
        self.assertIn(first.id, window.omitted_message_ids)

    def test_empty_window(self):
        window = ContextManager().build_window(10)
        self.assertEqual(window.estimated_tokens, 0)
        self.assertFalse(window.overflow)

    def test_budget_validation(self):
        with self.assertRaises(ValueError):
            ContextManager().build_window(-1)

    def test_default_counter_is_nonzero_for_unicode(self):
        self.assertGreater(estimate_utf8_tokens("नमस्ते 🌍"), 0)

    def test_tokenizer_adapter(self):
        fake = type("FakeTokenizer", (), {"encode": lambda self, text: list(text)})()
        self.assertEqual(tokenizer_counter(fake)("abc"), 3)

    def test_rejects_bad_token_counter_result(self):
        manager = ContextManager(token_counter=lambda text: -1)
        manager.add_message(role="user", content="hello")
        with self.assertRaises(ValueError):
            manager.build_window(100)

class PersistenceTests(unittest.TestCase):
    def test_json_round_trip(self):
        manager = ContextManager("persistent-chat")
        manager.add_message(role="system", content="rules", pinned=True, metadata={"source": "test"})
        manager.add_turn("hello", "hi", turn_index=1)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "nested" / "context.json"
            save_context(manager.snapshot(), path)
            restored = load_context(path)
        self.assertEqual(restored.to_dict(), manager.snapshot().to_dict())

    def test_rejects_unsupported_schema_version(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bad.json"
            path.write_text(json.dumps({"schema_version": 999, "messages": []}), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_context(path)

    def test_rejects_unknown_fields(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bad.json"
            path.write_text(json.dumps({
                "schema_version": 1, "conversation_id": "x",
                "created_at": "2026-01-01T00:00:00+00:00",
                "updated_at": "2026-01-01T00:00:00+00:00",
                "messages": [], "executable": "no",
            }), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_context(path)

    def test_rejects_invalid_message_payload(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bad.json"
            path.write_text(json.dumps({
                "schema_version": 1, "conversation_id": "x",
                "created_at": "2026-01-01T00:00:00+00:00",
                "updated_at": "2026-01-01T00:00:00+00:00",
                "messages": [{"role": "root", "content": "x", "id": "1",
                              "created_at": "2026-01-01T00:00:00+00:00"}],
            }), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_context(path)

if __name__ == "__main__":
    unittest.main()
