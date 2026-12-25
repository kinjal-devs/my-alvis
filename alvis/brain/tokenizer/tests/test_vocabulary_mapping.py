import unittest

from alvis.brain.tokenizer import Vocabulary


class VocabularyMappingTests(unittest.TestCase):
    def test_token_to_id_and_id_to_token_are_inverse(self):
        vocabulary = Vocabulary()
        token = b"\xf0\x9f\x8c\x8d"
        token_id = vocabulary.token_to_id(vocabulary.id_to_token(4 + 0x41))
        self.assertEqual(token_id, 4 + 0x41)
        self.assertEqual(vocabulary.id_to_token(vocabulary.token_to_id(token)), token)

    def test_mapping_rejects_special_slots(self):
        vocabulary = Vocabulary()
        for token_id in range(4):
            with self.subTest(token_id=token_id):
                with self.assertRaises(ValueError):
                    vocabulary.id_to_token(token_id)

    def test_mapping_rejects_invalid_types(self):
        vocabulary = Vocabulary()
        with self.assertRaises(TypeError):
            vocabulary.token_to_id("a")
        with self.assertRaises(TypeError):
            vocabulary.id_to_token(True)


if __name__ == "__main__":
    unittest.main()
