import unittest

from alvis.brain.tokenizer import Tokenizer
from alvis.brain.tokenizer.special_tokens import BOS_ID, EOS_ID


class EncodingTests(unittest.TestCase):
    def test_base_byte_encoding(self):
        tokenizer = Tokenizer()
        self.assertEqual(tokenizer.encode("A"), [ord("A") + 4])

    def test_optional_boundary_tokens(self):
        tokenizer = Tokenizer()
        self.assertEqual(tokenizer.encode("x", add_bos=True, add_eos=True),
                         [BOS_ID, ord("x") + 4, EOS_ID])

    def test_empty_text(self):
        self.assertEqual(Tokenizer().encode(""), [])


if __name__ == "__main__":
    unittest.main()
