"""Tests for token-level context sequence construction."""
import unittest

from alvis.intelligence.context_management import ContextManager
from alvis.intelligence.context_management.sequence import encode_context_window


class CharacterTokenizer:
    def encode(self, text):
        return [ord(char) for char in text]


class TokenSequenceTests(unittest.TestCase):
    def test_tracks_message_spans_and_positions(self):
        manager = ContextManager("sequence")
        first = manager.add_message(role="user", content="abc")
        second = manager.add_message(role="assistant", content="de")
        result = encode_context_window(manager.build_window(100), CharacterTokenizer())
        self.assertEqual(result.token_ids, (97, 98, 99, 100, 101))
        self.assertEqual(result.position_ids, (0, 1, 2, 3, 4))
        self.assertEqual(result.source_position_ids, (0, 1, 2, 3, 4))
        self.assertEqual(
            [(span.message_id, span.start, span.end) for span in result.message_spans],
            [(first.id, 0, 3), (second.id, 3, 5)],
        )
        self.assertEqual(result.attention_mask, (True,) * 5)

    def test_truncates_oldest_tokens_and_preserves_source_positions(self):
        manager = ContextManager("sequence")
        manager.add_message(role="user", content="abc")
        second = manager.add_message(role="assistant", content="def")
        result = encode_context_window(
            manager.build_window(100), CharacterTokenizer(), max_tokens=4
        )
        self.assertEqual(result.token_ids, (99, 100, 101, 102))
        self.assertEqual(result.position_ids, (0, 1, 2, 3))
        self.assertEqual(result.source_position_ids, (2, 3, 4, 5))
        self.assertEqual(result.truncated_tokens, 2)
        self.assertEqual(len(result.message_spans), 2)
        self.assertEqual(result.message_spans[0].start, 0)
        self.assertEqual(result.message_spans[0].end, 1)
        self.assertEqual(result.message_spans[1].message_id, second.id)
        self.assertEqual(result.message_spans[1].start, 1)

    def test_rejects_invalid_budget_and_token_ids(self):
        manager = ContextManager("sequence")
        manager.add_message(role="user", content="x")
        with self.assertRaises(ValueError):
            encode_context_window(manager.build_window(10), CharacterTokenizer(), max_tokens=-1)

        class BadTokenizer:
            def encode(self, text):
                return [-1]
        with self.assertRaises(ValueError):
            encode_context_window(manager.build_window(10), BadTokenizer())


if __name__ == "__main__":
    unittest.main()
