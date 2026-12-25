import json
import tempfile
import unittest
from pathlib import Path

from alvis.brain.tokenizer import Tokenizer, Vocabulary
from alvis.brain.tokenizer.bpe import train_bpe
from alvis.brain.tokenizer.normalization import normalize_text
from alvis.brain.tokenizer.serialization import load_model


class ValidationTests(unittest.TestCase):
    def test_invalid_text_type(self):
        with self.assertRaises(TypeError):
            Tokenizer().encode(123)

    def test_training_rejects_single_string_as_corpus(self):
        with self.assertRaises(TypeError):
            Tokenizer.train("this should be one text, not an iterable of characters")

    def test_invalid_token_ids(self):
        tokenizer = Tokenizer()
        for value in (-1, tokenizer.vocab_size, True, "4"):
            with self.subTest(value=value):
                with self.assertRaises((TypeError, ValueError)):
                    tokenizer.decode([value])

    def test_invalid_training_arguments(self):
        for kwargs in ({"vocab_size": 259}, {"vocab_size": True}, {"min_frequency": 0}):
            with self.subTest(kwargs=kwargs):
                with self.assertRaises((TypeError, ValueError)):
                    Tokenizer.train(["abc"], **kwargs)

    def test_invalid_normalization(self):
        with self.assertRaises(ValueError):
            normalize_text("text", "bad-mode")

    def test_invalid_vocabulary_hex(self):
        data = Vocabulary().to_dict()
        data["tokens_hex"][4] = "not-hex"
        with self.assertRaises(ValueError):
            Vocabulary.from_dict(data)

    def test_invalid_vocabulary_duplicate(self):
        data = Vocabulary().to_dict()
        data["tokens_hex"].append(data["tokens_hex"][4])
        with self.assertRaises(ValueError):
            Vocabulary.from_dict(data)

    def test_model_rejects_corrupt_merge(self):
        tokenizer = Tokenizer.train(["banana banana"], vocab_size=270)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.json"
            tokenizer.save(path)
            payload = json.loads(path.read_text(encoding="utf-8"))
            payload["merges"][0]["pair"] = [999999, 1]
            path.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_model(path)

    def test_model_rejects_wrong_merge_bytes(self):
        tokenizer = Tokenizer.train(["banana banana"], vocab_size=270)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.json"
            tokenizer.save(path)
            payload = json.loads(path.read_text(encoding="utf-8"))
            payload["merges"][0]["pair"] = [4, 4]
            path.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_model(path)

    def test_normalization_is_persisted(self):
        tokenizer = Tokenizer.train(["café café"], vocab_size=270, normalization="NFC")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "nested" / "tokenizer.json"
            tokenizer.save(path)
            loaded = Tokenizer.load(path)
            self.assertEqual(loaded.normalization, "NFC")
            self.assertEqual(loaded.decode(loaded.encode("cafe\u0301")), "café")

    def test_training_rejects_non_bytes(self):
        with self.assertRaises(TypeError):
            train_bpe(["not bytes"], Vocabulary(), 1)


if __name__ == "__main__":
    unittest.main()
