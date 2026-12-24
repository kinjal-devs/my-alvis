"""Tests for dependency-aware planning."""
import unittest
from alvis.intelligence.planning import Goal, Plan, PlanStep, PlanningEngine, StepStatus

class ModelTests(unittest.TestCase):
    def test_goal_requires_description(self):
        with self.assertRaises(ValueError):
            Goal("")

    def test_plan_requires_steps(self):
        with self.assertRaises(ValueError):
            Plan(Goal("Finish task"), ())

    def test_unknown_dependency_rejected(self):
        with self.assertRaises(ValueError):
            Plan(Goal("Finish task"), (PlanStep("Do work", id="a", depends_on=("missing",)),))

    def test_cycle_rejected(self):
        with self.assertRaises(ValueError):
            Plan(Goal("Finish task"), (
                PlanStep("First", id="a", depends_on=("b",)),
                PlanStep("Second", id="b", depends_on=("a",)),
            ))

    def test_duplicate_step_ids_rejected(self):
        with self.assertRaises(ValueError):
            Plan(Goal("Finish task"), (PlanStep("A", id="x"), PlanStep("B", id="x")))

    def test_payload_must_be_json_compatible(self):
        with self.assertRaises(TypeError):
            PlanStep("Do work", payload={"bad": object()})

    def test_cost_must_be_finite_and_nonnegative(self):
        for value in (-1, float("inf"), float("nan")):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    PlanStep("Do work", estimated_cost=value)

class PlanningTests(unittest.TestCase):
    def setUp(self):
        self.engine = PlanningEngine.create(
            Goal("Prepare a report", success_criteria=("Report reviewed",)),
            (
                PlanStep("Collect sources", id="collect"),
                PlanStep("Draft report", id="draft", depends_on=("collect",)),
                PlanStep("Review report", id="review", depends_on=("draft",)),
                PlanStep("Prepare slides", id="slides", depends_on=("collect",)),
            ),
            constraints=("Use verified sources",),
        )

    def test_topological_order_respects_dependencies(self):
        order = self.engine.topological_order()
        self.assertLess(order.index("collect"), order.index("draft"))
        self.assertLess(order.index("draft"), order.index("review"))
        self.assertLess(order.index("collect"), order.index("slides"))

    def test_only_dependency_ready_steps_are_offered(self):
        self.assertEqual({s.id for s in self.engine.ready_steps()}, {"collect"})

    def test_start_rejects_incomplete_dependencies(self):
        with self.assertRaises(ValueError):
            self.engine.start("draft")

    def test_complete_dependency_unlocks_children(self):
        self.engine.start("collect")
        self.engine.complete("collect")
        self.assertEqual({s.id for s in self.engine.ready_steps()}, {"draft", "slides"})

    def test_state_transitions_are_enforced(self):
        with self.assertRaises(ValueError):
            self.engine.complete("collect")
        self.engine.start("collect")
        self.engine.complete("collect")
        with self.assertRaises(ValueError):
            self.engine.start("collect")

    def test_blocked_step_does_not_unlock_dependents(self):
        self.engine.block("collect")
        self.assertEqual(self.engine.ready_steps(), ())
        with self.assertRaises(ValueError):
            self.engine.start("draft")

    def test_failed_step_does_not_unlock_dependents(self):
        self.engine.start("collect")
        self.engine.fail("collect")
        self.assertEqual(self.engine.ready_steps(), ())

    def test_skip_requires_completed_dependencies(self):
        with self.assertRaises(ValueError):
            self.engine.skip("draft")
        self.engine.start("collect")
        self.engine.complete("collect")
        self.engine.skip("draft")
        self.assertEqual(self.engine.statuses["draft"], StepStatus.SKIPPED)

    def test_progress_reflects_completion(self):
        self.engine.start("collect")
        self.engine.complete("collect")
        progress = self.engine.progress()
        self.assertEqual(progress.completed_count, 1)
        self.assertEqual(progress.total_steps, 4)
        self.assertFalse(progress.complete)

    def test_plan_completes_when_all_steps_completed_or_skipped(self):
        self.engine.start("collect")
        self.engine.complete("collect")
        self.engine.start("draft")
        self.engine.complete("draft")
        self.engine.skip("review")
        self.engine.start("slides")
        self.engine.complete("slides")
        self.assertTrue(self.engine.progress().complete)

    def test_unknown_step_rejected(self):
        with self.assertRaises(KeyError):
            self.engine.start("not-a-step")

if __name__ == "__main__":
    unittest.main()
