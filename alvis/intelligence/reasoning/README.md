# Reasoning

A dependency-free, inspectable symbolic reasoning baseline for the intelligence layer.

## Included

- Typed subject-predicate-object facts with source/evidence metadata and IDs.
- Triple patterns with variables prefixed by \`?\`.
- Positive Horn-style rules with one conclusion and validation that conclusion variables are grounded by premises.
- Deterministic forward chaining across multiple rounds.
- Structured queries against the current fact set.
- Recursive proof trees showing which rule and premise facts support each derived conclusion.
- Bounded execution using maximum fact and round limits, with explicit incomplete-run status.
- An adapter from Language Understanding relationship extraction to sourced facts.

## Quick start

    from alvis.intelligence.reasoning import Fact, Pattern, ReasoningEngine, Rule

    engine = ReasoningEngine()
    engine.add_fact(Fact("Mira", "is_a", "student"))
    engine.add_fact(Fact("student", "needs", "study_time"))
    engine.add_rule(Rule(
        "students_need_study_time",
        (Pattern("?person", "is_a", "student"),
         Pattern("student", "needs", "?need")),
        Pattern("?person", "needs", "?need"),
    ))

    result = engine.run()
    if not result.complete:
        raise RuntimeError(f"Reasoning stopped: {result.stop_reason}")
    conclusion = result.derived_facts[0]
    proof = engine.explain(conclusion)

## Semantics and safety

- Only exact string matching and explicitly registered rules are used.
- Variables are terms beginning with \`?\`; repeated variables must match the same value.
- Rules are positive: no negation-as-failure, arbitrary code execution, or expression evaluation.
- Conclusions are only created when every variable is grounded by a premise.
- Duplicate triples are deduplicated.
- Fact and inference-round caps prevent unbounded execution. If a cap is reached, the result explicitly reports incomplete reasoning.
- A proof tree exposes provenance; it does not imply that original assertions are true.

## Scope boundaries

This is symbolic rule-based inference, not a trained neural reasoner or general natural-language reasoning engine. It does not yet perform probabilistic inference, temporal reasoning, arithmetic, causal reasoning, contradiction resolution, planning, or autonomous decisions. Those capabilities require separate designs, data, evaluation, and safety constraints.

## Tests

    python -m unittest discover -s alvis/intelligence/reasoning/tests -v

## Acceptance checklist

- [x] Validated facts, patterns, and grounded rules.
- [x] Deterministic multi-round forward chaining.
- [x] Structured fact queries and duplicate suppression.
- [x] Recursive evidence/provenance explanations.
- [x] Explicit limits and incomplete-run reporting.
- [x] Language Understanding relationship adapter.
- [x] Unit tests and Python 3.11–3.13 CI.
