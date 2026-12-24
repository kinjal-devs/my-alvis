# Language Understanding

A dependency-free, deterministic baseline for turning raw text into an inspectable structured interpretation.

## Included capabilities

- Conservative Unicode normalization that preserves punctuation and line structure.
- Script-based language identification for several writing systems. Latin-script language identity is intentionally reported as undetermined rather than guessing English.
- Rule-based baseline intent labels: greeting, question, request, command, statement, exclamation, empty.
- Span-aware extraction for email addresses, URLs, dates, times, numbers, and quoted text.
- Conservative subject-predicate-object relationship patterns with evidence spans.
- Ambiguity signals for pronouns, missing prior context, underspecified references, and unstated comparison criteria.
- Typed result objects with JSON-serializable output and explicit confidence/method metadata.

## Quick start

```python
from alvis.intelligence.language_understanding import analyze

result = analyze("Could you find the release date for Python 3.13?")
print(result.intent.label)
print(result.entities)
print(result.to_dict())
```

## API

- `normalize_input(text, unicode_form="NFC")`
- `detect_language(text)`
- `classify_intent(text)`
- `extract_entities(text)`
- `extract_relationships(text)`
- `detect_ambiguities(text)`
- `LanguageUnderstandingPipeline(...).analyze(text)`

All extracted offsets refer to `AnalysisResult.normalized_text`, not the original string when Unicode normalization changes its length.

## Important limitations

This is an initial deterministic baseline, not a trained semantic parser or general multilingual language detector. It does not claim robust deep semantic understanding, coreference resolution, nuanced intent recognition, or broad named-entity recognition. Rule-based confidence values are heuristic and must not be interpreted as calibrated probabilities. Ambiguity flags are review signals, not proof that a request is ambiguous. Replaceable stage boundaries are provided so future trained models can improve each capability without changing the public result shape.

## Tests

```bash
python -m unittest discover -s alvis/intelligence/language_understanding/tests -v
```
