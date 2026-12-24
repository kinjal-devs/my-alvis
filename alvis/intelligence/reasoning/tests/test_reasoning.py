"""Tests for deterministic symbolic reasoning."""
from __future__ import annotations
import unittest
from alvis.intelligence.language_understanding import analyze
from alvis.intelligence.reasoning import Fact, Pattern, ReasoningEngine, Rule, facts_from_analysis

class ModelTests(unittest.TestCase):
    def test_fact_requires_nonempty_terms(self):
        with self.assertRaises(ValueError):
            Fact("", "likes", "tea")

    def test_rule_requires_premises(self):
        with self.assertRaises(ValueError):
            Rule("empty", (), Pattern("?x", "is", "ready"))

    def test_rule_conclusion_variables_must_be_bound(self):
        with self.assertRaises(ValueError):
            Rule("unsafe", (Pattern("?x", "likes", "tea"),), Pattern("?y", "knows", "?x"))

    def test_pattern_requires_nonempty_terms(self):
        with self.assertRaises(ValueError):
            Pattern("?x", "", "tea")

class EngineTests(unittest.TestCase):
    def test_add_fact_and_deduplicate_by_triple(self):
        engine = ReasoningEngine()
        first = engine.add_fact(subject="Mira", predicate="likes", object="tea")
        second = engine.add_fact(subject="Mira", predicate="likes", object="tea", source="another")
        self.assertIs(first, second)
        self.assertEqual(len(engine.facts), 1)

    def test_duplicate_rule_name_rejected(self):
        engine = ReasoningEngine()
        rule = Rule("r", (Pattern("?x", "likes", "tea"),), Pattern("?x", "enjoys", "tea"))
        engine.add_rule(rule)
        with self.assertRaises(ValueError):
            engine.add_rule(rule)

    def test_query_matches_constants_and_variables(self):
        engine = ReasoningEngine()
        engine.add_fact(subject="Mira", predicate="likes", object="tea")
        engine.add_fact(subject="Ari", predicate="likes", object="coffee")
        result = engine.query(Pattern("?person", "likes", "?drink"))
        self.assertEqual(len(result.matches), 2)
        self.assertEqual(len(engine.query(Pattern("Mira", "likes", "tea")).matches), 1)

    def test_forward_chaining_derives_conclusion(self):
        engine = ReasoningEngine()
        engine.add_fact(subject="Mira", predicate="is_a", object="student")
        engine.add_fact(subject="student", predicate="needs", object="study_time")
        engine.add_rule(Rule(
            "students_need_study_time",
            (Pattern("?person", "is_a", "student"), Pattern("student", "needs", "?need")),
            Pattern("?person", "needs", "?need"),
        ))
        result = engine.run()
        self.assertTrue(result.complete)
        self.assertEqual(len(result.derived_facts), 1)
        self.assertEqual(result.derived_facts[0].triple, ("Mira", "needs", "study_time"))

    def test_multi_round_transitive_inference(self):
        engine = ReasoningEngine()
        engine.add_fact(subject="A", predicate="parent_of", object="B")
        engine.add_fact(subject="B", predicate="parent_of", object="C")
        engine.add_rule(Rule(
            "ancestor_transitive",
            (Pattern("?x", "parent_of", "?y"), Pattern("?y", "parent_of", "?z")),
            Pattern("?x", "ancestor_of", "?z"),
        ))
        engine.add_rule(Rule(
            "parent_is_ancestor",
            (Pattern("?x", "parent_of", "?y"),),
            Pattern("?x", "ancestor_of", "?y"),
        ))
        result = engine.run()
        self.assertTrue(result.complete)
        self.assertIn(("A", "ancestor_of", "C"), [fact.triple for fact in result.derived_facts])

    def test_repeated_variable_enforces_equality(self):
        engine = ReasoningEngine()
        engine.add_fact(subject="A", predicate="same_as", object="B")
        engine.add_fact(subject="A", predicate="same_as", object="A")
        self.assertEqual(len(engine.query(Pattern("?x", "same_as", "?x")).matches), 1)

    def test_explanation_contains_rule_and_premises(self):
        engine = ReasoningEngine()
        source = engine.add_fact(subject="A", predicate="is_a", object="bird")
        engine.add_rule(Rule("birds_are_animals", (Pattern("?x", "is_a", "bird"),),
                             Pattern("?x", "is_a", "animal")))
        inferred = engine.run().derived_facts[0]
        proof = engine.explain(inferred)
        self.assertEqual(proof.rule_name, "birds_are_animals")
        self.assertEqual(proof.premises[0].fact.id, source.id)

    def test_fact_capacity_is_bounded(self):
        engine = ReasoningEngine(max_facts=1)
        engine.add_fact(subject="A", predicate="is_a", object="bird")
        with self.assertRaises(ValueError):
            engine.add_fact(subject="B", predicate="is_a", object="bird")

    def test_run_reports_fact_limit_without_partial_round_commit(self):
        engine = ReasoningEngine(max_facts=2)
        engine.add_fact(subject="A", predicate="is_a", object="bird")
        engine.add_rule(Rule("bird_animal", (Pattern("?x", "is_a", "bird"),),
                             Pattern("?x", "is_a", "animal")))
        engine.add_rule(Rule("bird_living", (Pattern("?x", "is_a", "bird"),),
                             Pattern("?x", "is_a", "living_thing")))
        result = engine.run()
        self.assertFalse(result.complete)
        self.assertEqual(result.stop_reason, "max_facts")
        self.assertEqual(result.facts, engine.facts)
        self.assertEqual(len(engine.facts), 1)

    def test_run_reports_round_limit(self):
        engine = ReasoningEngine(max_rounds=1)
        engine.add_fact(subject="A", predicate="parent_of", object="B")
        engine.add_fact(subject="B", predicate="parent_of", object="C")
        engine.add_rule(Rule("parent_ancestor", (Pattern("?x", "parent_of", "?y"),),
                             Pattern("?x", "ancestor_of", "?y")))
        engine.add_rule(Rule("ancestor_transitive", (
            Pattern("?x", "ancestor_of", "?y"), Pattern("?y", "parent_of", "?z")),
            Pattern("?x", "ancestor_of", "?z")))
        result = engine.run()
        self.assertFalse(result.complete)
        self.assertEqual(result.stop_reason, "max_rounds")

    def test_analysis_relationships_can_seed_facts(self):
        analysis = analyze("Mira likes tea.")
        facts = facts_from_analysis(analysis)
        self.assertTrue(all(fact.source == "language_understanding" for fact in facts))

    def test_rule_match_work_is_bounded(self):
        engine = ReasoningEngine(max_rule_matches=1)
        engine.add_fact(subject="A", predicate="likes", object="tea")
        engine.add_fact(subject="B", predicate="likes", object="tea")
        engine.add_rule(Rule("likes_teas", (Pattern("?x", "likes", "tea"),),
                             Pattern("?x", "enjoys", "tea")))
        result = engine.run()
        self.assertFalse(result.complete)
        self.assertEqual(result.stop_reason, "max_rule_matches")
        self.assertEqual(len(engine.facts), 2)

    def test_invalid_limits_rejected(self):
        with self.assertRaises(ValueError):
            ReasoningEngine(max_facts=0)
        with self.assertRaises(ValueError):
            ReasoningEngine(max_rounds=True)
        with self.assertRaises(ValueError):
            ReasoningEngine(max_rule_matches=0)

if __name__ == "__main__":
    unittest.main()
