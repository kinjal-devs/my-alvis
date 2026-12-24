import random
import unittest

from alvis.brain.tokenizer import Tokenizer
from alvis.brain.tokenizer.bpe import train_bpe
from alvis.brain.tokenizer.vocabulary import Vocabulary


class PropertyTests(unittest.TestCase):
    def test_all_byte_values_round_trip(self):
        tokenizer = Tokenizer()
        sample = bytes(range(256)).decode("latin-1")
        self.assertEqual(tokenizer.decode(tokenizer.encode(sample)), sample)

    def test_seeded_random_unicode_round_trips(self):
        rng = random.Random(20261224)
        alphabet = ["a", "Z", " ", "\n", "न", "म", "界", "🙂", "é", "\u0301", "🧠"]
        tokenizer = Tokenizer.train([" ".join(alphabet) * 5], vocab_size=400, min_frequency=1)
        for _ in range(100):
            sample = "".join(rng.choice(alphabet) for _ in range(rng.randrange(0, 80)))
            with self.subTest(sample=sample):
                self.assertEqual(tokenizer.decode(tokenizer.encode(sample)), sample)

    def test_training_is_deterministic(self):
        corpus = [b"abracadabra", b"banana bandana", b"abracadabra"]
        first_vocab = Vocabulary()
        second_vocab = Vocabulary()
        first = train_bpe(corpus, first_vocab, 30, min_frequency=1)
        second = train_bpe(corpus, second_vocab, 30, min_frequency=1)
        self.assertEqual(first, second)
        self.assertEqual(first_vocab.to_dict(), second_vocab.to_dict())

    def test_special_token_spellings_are_plain_text(self):
        tokenizer = Tokenizer()
        ids = tokenizer.encode("<|bos|><|eos|><|pad|>")
        self.assertTrue(all(token_id >= 4 for token_id in ids))


if __name__ == "__main__":
    unittest.main()
