"""Tests for explainable, constraint-aware decisions."""
import unittest

from alvis.intelligence.decision_making import (
    Alternative, Assessment, Criterion, DecisionEngine, DecisionOutcome,
    DecisionProblem, EvaluationStatus, ScoreRange,
)


def assessment(name, score, upper=None):
    return Assessment(name, ScoreRange(score, score if upper is None else upper))


class ModelTests(unittest.TestCase):
    def test_score_range_validation(self):
        for low, high in ((-0.1, 0.2), (0.8, 0.7), (0.0, 1.1), (float("nan"), 0.5)):
            with self.subTest(low=low, high=high):
                with self.assertRaises(ValueError):
                    ScoreRange(low, high)

    def test_criterion_requires_positive_finite_weight(self):
        for weight in (0, -1, float("inf")):
            with self.subTest(weight=weight):
                with self.assertRaises(ValueError):
                    Criterion("quality", weight=weight)

    def test_problem_rejects_duplicate_criteria(self):
        with self.assertRaises(ValueError):
            DecisionProblem("choose", (Criterion("cost"), Criterion("cost")),
                            (Alternative("A", (), "a"),))

    def test_problem_rejects_overflowing_total_weight(self):
        with self.assertRaises(ValueError):
            DecisionProblem(
                "choose",
                (Criterion("a", weight=1e308), Criterion("b", weight=1e308)),
                (Alternative("A", (), "a"),),
            )

    def test_problem_rejects_unknown_assessment(self):
        with self.assertRaises(ValueError):
            DecisionProblem("choose", (Criterion("quality"),),
                            (Alternative("A", (assessment("speed", 0.5),), "a"),))

    def test_alternative_rejects_duplicate_assessment(self):
        with self.assertRaises(ValueError):
            Alternative("A", (assessment("quality", 0.5), assessment("quality", 0.6)), "a")


class DecisionTests(unittest.TestCase):
    def test_selects_highest_weighted_conservative_score(self):
        problem = DecisionProblem(
            "choose a service",
            (Criterion("quality", weight=2), Criterion("cost", weight=1)),
            (
                Alternative("Option A", (assessment("quality", .9), assessment("cost", .5)), "a"),
                Alternative("Option B", (assessment("quality", .7), assessment("cost", .9)), "b"),
            ),
        )
        result = DecisionEngine().evaluate(problem)
        self.assertEqual(result.outcome, DecisionOutcome.SELECTED)
        self.assertEqual(result.selected_alternative_id, "a")
        self.assertIn("highest weighted conservative score", result.explanation)

    def test_hard_constraint_rejects_option_even_with_high_total(self):
        problem = DecisionProblem(
            "choose safely",
            (Criterion("reliability", weight=1, hard_minimum=.8), Criterion("price", weight=1)),
            (
                Alternative("Cheap but unreliable", (
                    assessment("reliability", .2), assessment("price", 1.0)), "bad"),
                Alternative("Reliable", (
                    assessment("reliability", .9), assessment("price", .4)), "good"),
            ),
        )
        result = DecisionEngine().evaluate(problem)
        self.assertEqual(result.selected_alternative_id, "good")
        bad = next(item for item in result.evaluations if item.alternative_id == "bad")
        self.assertEqual(bad.status, EvaluationStatus.REJECTED)
        self.assertEqual(bad.failed_constraints, ("reliability",))

    def test_missing_assessment_requests_more_information_not_zero(self):
        problem = DecisionProblem(
            "choose",
            (Criterion("quality"), Criterion("cost")),
            (
                Alternative("A", (assessment("quality", .9),), "a"),
                Alternative("B", (assessment("quality", .7), assessment("cost", .8)), "b"),
            ),
        )
        result = DecisionEngine().evaluate(problem)
        self.assertEqual(result.outcome, DecisionOutcome.NEEDS_INFORMATION)
        self.assertIsNone(result.selected_alternative_id)
        self.assertEqual(result.unresolved_alternative_ids, ("a",))
        missing = result.evaluations[0]
        self.assertIsNone(missing.expected_score)
        self.assertEqual(missing.missing_criteria, ("cost",))

    def test_uncertain_hard_constraint_requests_information(self):
        problem = DecisionProblem(
            "choose",
            (Criterion("safety", hard_minimum=.8),),
            (Alternative("Maybe", (assessment("safety", .7, .9),), "a"),),
        )
        result = DecisionEngine().evaluate(problem)
        self.assertEqual(result.outcome, DecisionOutcome.NEEDS_INFORMATION)
        self.assertEqual(result.evaluations[0].status, EvaluationStatus.UNCERTAIN)
        self.assertEqual(result.evaluations[0].uncertain_constraints, ("safety",))

    def test_all_hard_constraint_failures_produce_no_valid_option(self):
        problem = DecisionProblem(
            "choose",
            (Criterion("quality", hard_minimum=.8),),
            (
                Alternative("A", (assessment("quality", .2),), "a"),
                Alternative("B", (assessment("quality", .4),), "b"),
            ),
        )
        result = DecisionEngine().evaluate(problem)
        self.assertEqual(result.outcome, DecisionOutcome.NO_VALID_ALTERNATIVE)
        self.assertIsNone(result.selected_alternative_id)

    def test_equal_scores_are_reported_as_tie(self):
        problem = DecisionProblem(
            "choose",
            (Criterion("quality"),),
            (
                Alternative("A", (assessment("quality", .8),), "a"),
                Alternative("B", (assessment("quality", .8),), "b"),
            ),
        )
        result = DecisionEngine().evaluate(problem)
        self.assertEqual(result.outcome, DecisionOutcome.TIED)
        self.assertEqual(result.tied_alternative_ids, ("a", "b"))

    def test_uncertainty_uses_lower_bound_for_ranking(self):
        problem = DecisionProblem(
            "choose robustly",
            (Criterion("quality"),),
            (
                Alternative("Wide estimate", (assessment("quality", .7, .95),), "wide"),
                Alternative("Consistent", (assessment("quality", .8, .85),), "steady"),
            ),
        )
        result = DecisionEngine().evaluate(problem)
        self.assertEqual(result.selected_alternative_id, "steady")
        wide = result.evaluations[0]
        self.assertAlmostEqual(wide.expected_score, .825)
        self.assertAlmostEqual(wide.conservative_score, .7)

    def test_rejected_candidate_does_not_block_selection_with_missing_data(self):
        problem = DecisionProblem(
            "choose",
            (Criterion("must-have", hard_minimum=.8), Criterion("cost")),
            (
                Alternative("Rejected incomplete", (assessment("must-have", .1),), "bad"),
                Alternative("Valid", (assessment("must-have", .9), assessment("cost", .7)), "good"),
            ),
        )
        result = DecisionEngine().evaluate(problem)
        self.assertEqual(result.outcome, DecisionOutcome.SELECTED)
        self.assertEqual(result.selected_alternative_id, "good")

    def test_tie_tolerance_validation(self):
        for value in (-1, 1, float("nan")):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    DecisionEngine(tie_tolerance=value)

    def test_non_problem_input_rejected(self):
        with self.assertRaises(TypeError):
            DecisionEngine().evaluate("choose something")


if __name__ == "__main__":
    unittest.main()
