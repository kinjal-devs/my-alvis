"""Composable language-understanding pipeline with explicit baseline limits."""
from __future__ import annotations
from .ambiguity import detect_ambiguities
from .entities import extract_entities
from .intent import classify_intent
from .language import detect_language
from .models import AnalysisResult
from .normalization import normalize_input
from .relationships import extract_relationships


class LanguageUnderstandingPipeline:
    """Analyze text into a typed, inspectable interpretation.

    The default implementation is deterministic and dependency-free. It is a
    baseline, not a substitute for a trained multilingual semantic model.
    Individual stages can be replaced or extended without changing the result API.
    """
    def __init__(self, *, unicode_form: str = "NFC") -> None:
        if unicode_form not in {"none", "NFC", "NFKC"}:
            raise ValueError("unicode_form must be 'none', 'NFC', or 'NFKC'.")
        self.unicode_form = unicode_form

    def analyze(self, text: str) -> AnalysisResult:
        normalized = normalize_input(text, unicode_form=self.unicode_form)
        language = detect_language(normalized)
        intent = classify_intent(normalized)
        entities = extract_entities(normalized)
        relationships = extract_relationships(normalized)
        ambiguities = detect_ambiguities(normalized)
        confidence = round(min(language.confidence, intent.confidence), 3) if normalized else 0.0
        structured = {
            "intent": intent.label,
            "language": language.code,
            "entity_count": len(entities),
            "relationship_count": len(relationships),
            "needs_clarification": bool(ambiguities),
        }
        return AnalysisResult(
            original_text=text, normalized_text=normalized, language=language,
            intent=intent, entities=entities, relationships=relationships,
            ambiguities=ambiguities, confidence=confidence, structured=structured,
        )


def analyze(text: str) -> AnalysisResult:
    """Convenience API using the default pipeline."""
    return LanguageUnderstandingPipeline().analyze(text)
