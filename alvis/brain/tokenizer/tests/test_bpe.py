import unittest

from alvis.brain.tokenizer.bpe import apply_bpe, train_bpe
from alvis.brain.tokenizer.vocabulary import Vocabulary


class BPETests(unittest.TestCase):
    def test_training_learns_repeated_pair(self):
        vocab = Vocabulary()
        merges = train_bpe([b"abab", b"abab"], vocab, num_merges=1, min_frequency=2)
        self.assertEqual(len(merges), 1)
        self.assertEqual(vocab.token_bytes(merges[0][1]), b"ab")

    def test_apply_merges(self):
        vocab = Vocabulary()
        merges = train_bpe([b"abab", b"abab"], vocab, num_merges=1)
        self.assertEqual(apply_bpe([ord("a") + 4, ord("b") + 4], merges), [merges[0][1]])

    def test_invalid_merge_count(self):
        with self.assertRaises(ValueError):
            train_bpe([b"abc"], Vocabulary(), -1)


if __name__ == "__main__":
    unittest.main()
