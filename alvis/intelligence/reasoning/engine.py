"""Deterministic forward-chaining reasoning with provenance."""
from __future__ import annotations
from collections.abc import Iterable
from .models import Fact, Pattern, ProofNode, QueryResult, ReasoningResult, Rule

def _is_variable(term: str) -> bool:
    return term.startswith("?")

def _unify(pattern_term: str, value: str, bindings: dict[str, str]) -> dict[str, str] | None:
    if not _is_variable(pattern_term):
        return bindings if pattern_term == value else None
    existing = bindings.get(pattern_term)
    if existing is not None and existing != value:
        return None
    updated = dict(bindings)
    updated[pattern_term] = value
    return updated

def _match(pattern: Pattern, fact: Fact, bindings: dict[str, str]) -> dict[str, str] | None:
    current = bindings
    for expected, actual in zip((pattern.subject, pattern.predicate, pattern.object), fact.triple):
        current = _unify(expected, actual, current)
        if current is None:
            return None
    return current

def _instantiate(pattern: Pattern, bindings: dict[str, str]) -> tuple[str, str, str]:
    terms = (pattern.subject, pattern.predicate, pattern.object)
    return tuple(bindings.get(term, term) if _is_variable(term) else term for term in terms)

class ReasoningEngine:
    """Bounded symbolic engine using positive triple-pattern rules.

    It deliberately excludes negation, expression evaluation, probabilistic
    inference, and unrestricted natural-language deduction.
    """
    def __init__(self, *, max_facts: int = 10_000, max_rounds: int = 100,
                 max_rule_matches: int = 100_000) -> None:
        for value, name in ((max_facts, "max_facts"), (max_rounds, "max_rounds"),
                            (max_rule_matches, "max_rule_matches")):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer.")
        self.max_facts = max_facts
        self.max_rounds = max_rounds
        self.max_rule_matches = max_rule_matches
        self._facts: list[Fact] = []
        self._fact_by_triple: dict[tuple[str, str, str], Fact] = {}
        self._fact_by_id: dict[str, Fact] = {}
        self._rules: list[Rule] = []
        self._rule_names: set[str] = set()

    @property
    def facts(self) -> tuple[Fact, ...]:
        return tuple(self._facts)

    @property
    def rules(self) -> tuple[Rule, ...]:
        return tuple(self._rules)

    def add_fact(self, fact: Fact | None = None, *, subject: str | None = None,
                 predicate: str | None = None, object: str | None = None,
                 source: str = "asserted", evidence: str | None = None) -> Fact:
        if fact is None:
            if subject is None or predicate is None or object is None:
                raise ValueError("provide a Fact or subject, predicate, and object.")
            fact = Fact(subject, predicate, object, source=source, evidence=evidence)
        elif any(value is not None for value in (subject, predicate, object)) or source != "asserted" or evidence is not None:
            raise ValueError("do not combine a Fact with fact fields.")
        if not isinstance(fact, Fact):
            raise TypeError("fact must be a Fact.")
        existing = self._fact_by_triple.get(fact.triple)
        if existing is not None:
            return existing
        if len(self._facts) >= self.max_facts:
            raise ValueError("maximum fact capacity reached.")
        if fact.id in self._fact_by_id:
            raise ValueError(f"duplicate fact id: {fact.id}")
        self._facts.append(fact)
        self._fact_by_triple[fact.triple] = fact
        self._fact_by_id[fact.id] = fact
        return fact

    def add_facts(self, facts: Iterable[Fact]) -> tuple[Fact, ...]:
        return tuple(self.add_fact(fact) for fact in facts)

    def add_rule(self, rule: Rule) -> Rule:
        if not isinstance(rule, Rule):
            raise TypeError("rule must be a Rule.")
        if rule.name in self._rule_names:
            raise ValueError(f"duplicate rule name: {rule.name}")
        self._rules.append(rule)
        self._rule_names.add(rule.name)
        return rule

    def query(self, pattern: Pattern) -> QueryResult:
        if not isinstance(pattern, Pattern):
            raise TypeError("pattern must be a Pattern.")
        matches = tuple(fact for fact in self._facts if _match(pattern, fact, {}) is not None)
        return QueryResult(pattern=pattern, matches=matches)

    def _rule_matches(self, rule: Rule):
        def visit(index: int, bindings: dict[str, str], matched: tuple[Fact, ...]):
            if index == len(rule.premises):
                yield bindings, matched
                return
            premise = rule.premises[index]
            for fact in self._facts:
                updated = _match(premise, fact, bindings)
                if updated is not None:
                    yield from visit(index + 1, updated, matched + (fact,))
        yield from visit(0, {}, ())

    def run(self) -> ReasoningResult:
        derived: list[Fact] = []
        rounds = 0
        stop_reason = "saturated"
        for round_number in range(1, self.max_rounds + 1):
            rounds = round_number
            additions: list[Fact] = []
            pending = set()
            match_count = 0
            for rule in self._rules:
                for bindings, premises in self._rule_matches(rule):
                    match_count += 1
                    if match_count > self.max_rule_matches:
                        return ReasoningResult(tuple(self._facts), tuple(derived),
                                               rounds, False, "max_rule_matches")
                    triple = _instantiate(rule.conclusion, bindings)
                    if triple in self._fact_by_triple or triple in pending:
                        continue
                    if len(self._facts) + len(additions) >= self.max_facts:
                        stop_reason = "max_facts"
                        return ReasoningResult(tuple(self._facts), tuple(derived),
                                               rounds, False, stop_reason)
                    additions.append(Fact(*triple, source="inference", derived_by=rule.name,
                                          premise_ids=tuple(item.id for item in premises)))
                    pending.add(triple)
            if not additions:
                rounds -= 1
                break
            for fact in additions:
                self._facts.append(fact)
                self._fact_by_triple[fact.triple] = fact
                self._fact_by_id[fact.id] = fact
            derived.extend(additions)
            if round_number == self.max_rounds:
                stop_reason = "max_rounds"
        complete = stop_reason == "saturated"
        return ReasoningResult(tuple(self._facts), tuple(derived), rounds, complete, stop_reason)

    def explain(self, fact_or_id: Fact | str) -> ProofNode:
        fact_id = fact_or_id.id if isinstance(fact_or_id, Fact) else fact_or_id
        if not isinstance(fact_id, str) or fact_id not in self._fact_by_id:
            raise KeyError(f"unknown fact: {fact_id!r}")
        return self._explain(fact_id, set())

    def _explain(self, fact_id: str, visiting: set[str]) -> ProofNode:
        if fact_id in visiting:
            raise ValueError("cycle detected in fact provenance.")
        fact = self._fact_by_id[fact_id]
        if fact.derived_by is None:
            return ProofNode(fact=fact)
        children = tuple(self._explain(item, visiting | {fact_id}) for item in fact.premise_ids)
        return ProofNode(fact=fact, rule_name=fact.derived_by, premises=children)

def facts_from_analysis(result: object) -> tuple[Fact, ...]:
    """Convert extracted language-understanding relationships into sourced facts."""
    relationships = getattr(result, "relationships", None)
    if relationships is None:
        raise TypeError("result must expose a relationships collection.")
    facts = []
    for relationship in relationships:
        try:
            facts.append(Fact(subject=relationship.subject, predicate=relationship.predicate,
                              object=relationship.object, source="language_understanding",
                              evidence=relationship.evidence))
        except AttributeError as exc:
            raise TypeError("each relationship must expose subject, predicate, object, and evidence.") from exc
    return tuple(facts)
