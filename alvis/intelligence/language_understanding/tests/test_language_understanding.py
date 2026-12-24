"""Tests for the dependency-free language-understanding baseline."""
import unittest
from alvis.intelligence.language_understanding import LanguageUnderstandingPipeline, analyze
from alvis.intelligence.language_understanding.ambiguity import detect_ambiguities
from alvis.intelligence.language_understanding.entities import extract_entities
from alvis.intelligence.language_understanding.intent import classify_intent
from alvis.intelligence.language_understanding.language import detect_language
from alvis.intelligence.language_understanding.normalization import normalize_input
from alvis.intelligence.language_understanding.relationships import extract_relationships


class NormalizationTests(unittest.TestCase):
    def test_newlines_and_unicode_are_normalized(self):
        self.assertEqual(normalize_input("  cafe\\u0301\\r\\nhello  "), "café\\nhello")
    def test_invalid_input_and_mode(self):
        with self.assertRaises(TypeError): normalize_input(4)
        with self.assertRaises(ValueError): normalize_input("x", unicode_form="bad")


class LanguageTests(unittest.TestCase):
    def test_devanagari_script(self):
        result = detect_language("नमस्ते दुनिया")
        self.assertEqual(result.code, "hi")
    def test_latin_is_not_mislabelled_english(self):
        self.assertEqual(detect_language("bonjour").code, "und")
    def test_empty_is_undetermined(self):
        self.assertEqual(detect_language("123 !").code, "und")


class IntentTests(unittest.TestCase):
    def test_question(self): self.assertEqual(classify_intent("What time is it?").label, "question")
    def test_request(self): self.assertEqual(classify_intent("Could you explain this?").label, "request")
    def test_command(self): self.assertEqual(classify_intent("Explain transformers").label, "command")
    def test_statement(self): self.assertEqual(classify_intent("The sky is blue.").label, "statement")


class EntityTests(unittest.TestCase):
    def test_extracts_email_url_date_and_number(self):
        entities = extract_entities("Mail a@b.com, visit https://example.com on 2026-12-24; count 42.")
        self.assertEqual([e.label for e in entities], ["EMAIL", "URL", "DATE", "NUMBER"])
    def test_spans_point_to_source(self):
        text = "Use 128 tokens"
        entity = extract_entities(text)[0]
        self.assertEqual(text[entity.start:entity.end], entity.text)


class RelationshipAndAmbiguityTests(unittest.TestCase):
    def test_extracts_simple_relationship(self):
        relations = extract_relationships("Ada created Python")
        self.assertTrue(any(r.subject == "Ada" and r.predicate == "created" and r.object == "Python" for r in relations))
    def test_flags_context_dependent_reference(self):
        self.assertTrue(detect_ambiguities("Make it better"))


class PipelineTests(unittest.TestCase):
    def test_returns_serializable_structured_result(self):
        result = analyze("Could you email a@b.com?")
        payload = result.to_dict()
        self.assertEqual(payload["intent"]["label"], "request")
        self.assertEqual(payload["entities"][0]["label"], "EMAIL")
        self.assertIn("needs_clarification", payload["structured"])
    def test_empty_input(self):
        result = LanguageUnderstandingPipeline().analyze("  ")
        self.assertEqual(result.intent.label, "empty")
        self.assertEqual(result.confidence, 0.0)
    def test_non_string_rejected(self):
        with self.assertRaises(TypeError): analyze(None)


if __name__ == "__main__":
    unittest.main()
