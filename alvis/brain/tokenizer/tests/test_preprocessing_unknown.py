import unittest

from alvis.brain.tokenizer.preprocessing import preprocess_corpus, preprocess_text
from alvis.brain.tokenizer.special_tokens import UNK_ID
from alvis.brain.tokenizer.tokenizer import Tokenizer
from alvis.brain.tokenizer.unknown import resolve_token_id
from alvis.brain.tokenizer.vocabulary import Vocabulary


class PreprocessingTests(unittest.TestCase):
    def test_preserves_whitespace_punctuation_and_case(self):
        text = "  Hello,\tWORLD!\n"
        self.assertEqual(preprocess_text(text), text)

    def test_applies_configured_unicode_normalization(self):
        self.assertEqual(preprocess_text("e\u0301", "NFC"), "é")

    def test_rejects_non_string_and_surrogates(self):
        with self.assertRaises(TypeError):
            preprocess_text(123)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            preprocess_text("\ud800")

    def test_preprocesses_corpus(self):
        self.assertEqual(preprocess_corpus(["a", "e\u0301"], "NFC"), ["a", "é"])

    def test_tokenizer_uses_preprocessing_on_encode_and_train(self):
        tokenizer = Tokenizer.train(["e\u0301", "é"], vocab_size=260, normalization="NFC")
        self.assertEqual(tokenizer.encode("e\u0301"), tokenizer.encode("é"))


class UnknownTokenTests(unittest.TestCase):
    def test_unknown_piece_raises_by_default(self):
        with self.assertRaises(KeyError):
            resolve_token_id(b"not-in-vocabulary", Vocabulary())

    def test_unknown_piece_can_map_to_unk(self):
        self.assertEqual(resolve_token_id(b"not-in-vocabulary", Vocabulary(), "unk"), UNK_ID)

    def test_invalid_policy_is_rejected(self):
        with self.assertRaises(ValueError):
            resolve_token_id(b"x", Vocabulary(), "ignore")  # type: ignore[arg-type]

    def test_arbitrary_unicode_never_emits_unk(self):
        tokenizer = Tokenizer()
        text = "नमस्ते 🌍 你好"
        ids = tokenizer.encode(text)
        self.assertNotIn(UNK_ID, ids)
        self.assertEqual(tokenizer.decode(ids), text)


if __name__ == "__main__":
    unittest.main()
