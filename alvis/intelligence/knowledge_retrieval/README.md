# Knowledge Retrieval

A bounded, traceable retrieval baseline for the general-purpose language model. It searches documents explicitly supplied by the caller and returns ranked passages with source metadata and exact offsets.

## Capabilities

- Ingest caller-provided UTF-8 text as typed source documents. A URI is stored as descriptive provenance only; the index never fetches URLs or executes document content.
- Split long documents into overlapping passages while preserving exact character offsets into the original text.
- Build a local lexical index and rank matches with a BM25-style scoring function.
- Filter by source label and required tags; bound query length, result count, document count, chunk count, and source size.
- Detect exact-content duplicates without replacing an existing document.
- Return matched terms, scores, source identity, and citation metadata for every passage.
- Remove indexed documents and rebuild the in-memory index.
- Persist source documents as versioned JSON using atomic replacement and strict validation.

## Basic use

```python
from alvis.intelligence.knowledge_retrieval import KnowledgeDocument, KnowledgeIndex

index = KnowledgeIndex()
document = KnowledgeDocument(
    title="Python guide",
    content="Python is a programming language.",
    source="user_supplied_file",
    source_uri="file://python-guide.txt",
    tags=("programming",),
)
index.add_document(document)
for result in index.search("programming language"):
    print(result.score, result.chunk.text, result.citation)
```

## Boundaries

This component is distinct from Memory Integration: memory stores approved durable user/context records; knowledge retrieval searches a supplied reference corpus. It does not browse the web, download URLs, parse arbitrary file formats, perform embedding/vector search, establish source truth, or synthesize answers. The caller is responsible for obtaining documents, evaluating source trust, and presenting citations with generated answers. Lexical retrieval can miss paraphrases and may return passages that share words but are not substantively relevant.
