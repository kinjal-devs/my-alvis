from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from alvis.intelligence.knowledge_retrieval import (
    KnowledgeDocument, KnowledgeIndex, load_index, save_index, tokenize,
)


def doc(title: str, content: str, **kwargs) -> KnowledgeDocument:
    source = kwargs.pop("source", "manual")
    return KnowledgeDocument(title=title, content=content, source=source, **kwargs)


class KnowledgeDocumentTests(unittest.TestCase):
    def test_validation_and_metadata(self):
        item = doc("Guide", "A useful guide.", tags=("guide",), metadata={"version": 1})
        self.assertEqual(item.metadata["version"], 1)
        with self.assertRaises(ValueError):
            doc("", "text")
        with self.assertRaises(TypeError):
            doc("Guide", "text", metadata={"bad": object()})

    def test_unicode_tokenization(self):
        self.assertIn("नमस्ते", tokenize("नमस्ते दुनिया"))
        self.assertEqual(tokenize("Python PYTHON"), ("python", "python"))


class KnowledgeIndexTests(unittest.TestCase):
    def setUp(self):
        self.index = KnowledgeIndex(chunk_size=120, overlap=20)

    def test_ingestion_and_duplicate_detection(self):
        first = doc("Python", "Python is a programming language.")
        second = doc("Renamed", "Python is a programming language.")
        result = self.index.add_document(first)
        duplicate = self.index.add_document(second)
        self.assertEqual(result.outcome, "indexed")
        self.assertEqual(duplicate.outcome, "duplicate")
        self.assertEqual(duplicate.duplicate_document_id, first.id)
        self.assertEqual(self.index.stats.document_count, 1)

    def test_search_ranks_relevant_passage_and_cites_offsets(self):
        self.index.add_document(doc("Cooking", "A recipe describes cooking vegetables and preparing soup."))
        source = doc("Python guide", "Python is a programming language. Python supports modules and packages.")
        self.index.add_document(source)
        results = self.index.search("Python programming language")
        self.assertTrue(results)
        self.assertEqual(results[0].chunk.title, "Python guide")
        citation = results[0].citation
        self.assertEqual(citation["document_id"], source.id)
        self.assertEqual(source.content[citation["start"]:citation["end"]], citation["excerpt"])

    def test_filters_by_source_and_tags(self):
        self.index.add_document(doc("Tagged", "Searchable content about astronomy.", source="book", tags=("science",)))
        self.index.add_document(doc("Other", "Searchable content about astronomy.", source="web"))
        self.assertEqual(len(self.index.search("astronomy", source="book")), 1)
        self.assertEqual(len(self.index.search("astronomy", tags=("science",))), 1)
        self.assertEqual(self.index.search("astronomy", tags=("missing",)), ())

    def test_chunks_preserve_exact_offsets_and_overlap(self):
        text = ("First paragraph about retrieval. " * 8) + "\n" + ("Second paragraph about indexing. " * 8)
        index = KnowledgeIndex(chunk_size=120, overlap=20)
        index.add_document(doc("Long", text))
        self.assertGreater(len(index.chunks), 1)
        for chunk in index.chunks:
            self.assertEqual(text[chunk.start:chunk.end], chunk.text)

    def test_remove_document(self):
        item = doc("Remove", "unique searchable content")
        self.index.add_document(item)
        self.assertTrue(self.index.remove_document(item.id))
        self.assertFalse(self.index.remove_document(item.id))
        self.assertEqual(self.index.stats.chunk_count, 0)

    def test_bounded_query_and_result_count(self):
        self.index.add_document(doc("Test", "bounded retrieval testing"))
        with self.assertRaises(ValueError):
            self.index.search("x" * 513)
        with self.assertRaises(ValueError):
            self.index.search("test", limit=21)

    def test_empty_query_returns_no_results(self):
        self.index.add_document(doc("Test", "some content"))
        self.assertEqual(self.index.search("   "), ())


class KnowledgePersistenceTests(unittest.TestCase):
    def test_round_trip_preserves_searchable_documents(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "nested" / "index.json"
            index = KnowledgeIndex()
            item = doc("Reference", "Knowledge retrieval returns cited passages.", tags=("reference",))
            index.add_document(item)
            save_index(index, path)
            restored = load_index(path)
            self.assertEqual(restored.documents, index.documents)
            self.assertEqual(restored.search("cited passages")[0].chunk.document_id, item.id)

    def test_rejects_invalid_schema_and_unknown_fields(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "index.json"
            path.write_text(json.dumps({"schema_version": 2}), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_index(path)
            path.write_text(json.dumps({"schema_version": 1, "chunk_size": 1200,
                                        "overlap": 150, "documents": [], "extra": True}), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_index(path)


if __name__ == "__main__":
    unittest.main()
