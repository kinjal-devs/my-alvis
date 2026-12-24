import tempfile
import unittest
from pathlib import Path

from alvis.brain.tokenizer import Tokenizer


class RoundTripTests(unittest.TestCase):
    def test_unicode_round_trip_without_training(self):
        tokenizer = Tokenizer()
        samples = ["", "Hello, world!", "नमस्ते", "こんにちは", "🌍🚀", "e\u0301"]
        for sample in samples:
            with self.subTest(sample=sample):
                self.assertEqual(tokenizer.decode(tokenizer.encode(sample)), sample)

    def test_trained_tokenizer_round_trip(self):
        tokenizer = Tokenizer.train(
            ["hello hello world", "hello there", "world hello"],
            vocab_size=280,
            min_frequency=2,
        )
        sample = "hello world 🌍"
        self.assertEqual(tokenizer.decode(tokenizer.encode(sample)), sample)

    def test_save_and_load(self):
        tokenizer = Tokenizer.train(["banana bandana", "banana"], vocab_size=275)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "tokenizer.json"
            tokenizer.save(path)
            loaded = Tokenizer.load(path)
            sample = "banana 🍌"
            self.assertEqual(loaded.decode(loaded.encode(sample)), sample)


if __name__ == "__main__":
    unittest.main()
