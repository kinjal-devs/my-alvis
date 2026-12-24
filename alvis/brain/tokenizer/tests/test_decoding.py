import unittest

from alvis.brain.tokenizer import Tokenizer
from alvis.brain.tokenizer.special_tokens import BOS_ID, EOS_ID


class DecodingTests(unittest.TestCase):
    def test_decode_utf8(self):
        tokenizer = Tokenizer()
        text = "Hello, नमस्ते 🌍"
        self.assertEqual(tokenizer.decode(tokenizer.encode(text)), text)

    def test_special_tokens_can_be_skipped(self):
        tokenizer = Tokenizer()
        ids = [BOS_ID, ord("a") + 4, EOS_ID]
        self.assertEqual(tokenizer.decode(ids), "a")

    def test_special_tokens_can_be_shown(self):
        tokenizer = Tokenizer()
        ids = [BOS_ID, ord("a") + 4, EOS_ID]
        self.assertEqual(tokenizer.decode(ids, skip_special_tokens=False),
                         "<|bos|>a<|eos|>")


if __name__ == "__main__":
    unittest.main()
