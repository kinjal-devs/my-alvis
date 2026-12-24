"""Explainable weighted decision evaluation with hard constraints."""
from __future__ import annotations

from .models import (
    AlternativeEvaluation,
    CriterionContribution,
    DecisionOutcome,
    DecisionProblem,
    DecisionResult,
    EvaluationStatus,
)


class DecisionEngine:
    """Evaluate explicit alternatives; never execute the selected option.

    Scores are normalized to [0, 1]. Hard constraints are checked against
    conservative lower bounds. Among fully assessed feasible alternatives,
    the highest weighted conservative score wins. Potentially viable options
    with missing or threshold-straddling information prevent a final choice.
    """

    def __init__(self, *, tie_tolerance: float = 1e-9) -> None:
        if isinstance(tie_tolerance, bool) or not isinstance(tie_tolerance, (int, float)):
            raise TypeError("tie_tolerance must be a number.")
        if not 0 <= tie_tolerance < 1:
            raise ValueError("tie_tolerance must be at least 0 and less than 1.")
        self.tie_tolerance = float(tie_tolerance)

    def evaluate(self, problem: DecisionProblem) -> DecisionResult:
        if not isinstance(problem, DecisionProblem):
            raise TypeError("problem must be a DecisionProblem.")

        total_weight = sum(criterion.weight for criterion in problem.criteria)
        evaluations = tuple(
            self._evaluate_alternative(problem, alternative, total_weight)
            for alternative in problem.alternatives
        )

        unresolved = tuple(
            item.alternative_id for item in evaluations
            if item.status in (EvaluationStatus.INCOMPLETE, EvaluationStatus.UNCERTAIN)
        )
        eligible = [item for item in evaluations if item.status == EvaluationStatus.ELIGIBLE]

        # An unresolved candidate may still be feasible and better. Do not
        # manufacture certainty by silently treating missing data as zero.
        if unresolved:
            return DecisionResult(
                decision_id=problem.id,
                objective=problem.objective,
                outcome=DecisionOutcome.NEEDS_INFORMATION,
                selected_alternative_id=None,
                tied_alternative_ids=(),
                evaluations=evaluations,
                unresolved_alternative_ids=unresolved,
                explanation=(
                    "A final choice is deferred because one or more potentially "
                    "viable alternatives have missing or threshold-uncertain assessments."
                ),
            )

        if not eligible:
            return DecisionResult(
                decision_id=problem.id,
                objective=problem.objective,
                outcome=DecisionOutcome.NO_VALID_ALTERNATIVE,
                selected_alternative_id=None,
                tied_alternative_ids=(),
                evaluations=evaluations,
                unresolved_alternative_ids=(),
                explanation="No alternative satisfies all hard constraints.",
            )

        best_score = max(item.conservative_score for item in eligible if item.conservative_score is not None)
        tied = tuple(
            item.alternative_id for item in eligible
            if item.conservative_score is not None
            and best_score - item.conservative_score <= self.tie_tolerance
        )
        if len(tied) > 1:
            return DecisionResult(
                decision_id=problem.id,
                objective=problem.objective,
                outcome=DecisionOutcome.TIED,
                selected_alternative_id=None,
                tied_alternative_ids=tied,
                evaluations=evaluations,
                unresolved_alternative_ids=(),
                explanation=(
                    "Multiple feasible alternatives have equal conservative weighted "
                    "scores within the configured tie tolerance; no arbitrary tie-break was applied."
                ),
            )

        selected = tied[0]
        return DecisionResult(
            decision_id=problem.id,
            objective=problem.objective,
            outcome=DecisionOutcome.SELECTED,
            selected_alternative_id=selected,
            tied_alternative_ids=(),
            evaluations=evaluations,
            unresolved_alternative_ids=(),
            explanation=(
                f"Selected {selected!r}: it has the highest weighted conservative "
                "score among fully assessed alternatives satisfying every hard constraint."
            ),
        )

    def _evaluate_alternative(self, problem, alternative, total_weight):
        by_name = {item.criterion: item.score for item in alternative.assessments}
        missing = tuple(item.name for item in problem.criteria if item.name not in by_name)
        failed: list[str] = []
        uncertain: list[str] = []
        contributions: list[CriterionContribution] = []

        for criterion in problem.criteria:
            score = by_name.get(criterion.name)
            if score is None:
                continue
            fraction = criterion.weight / total_weight
            contributions.append(CriterionContribution(
                criterion=criterion.name,
                weight_fraction=fraction,
                score=score,
                weighted_lower=fraction * score.lower,
                weighted_upper=fraction * score.upper,
            ))
            if criterion.hard_minimum is not None:
                if score.upper < criterion.hard_minimum:
                    failed.append(criterion.name)
                elif score.lower < criterion.hard_minimum:
                    uncertain.append(criterion.name)

        if failed:
            status = EvaluationStatus.REJECTED
        elif missing:
            status = EvaluationStatus.INCOMPLETE
        elif uncertain:
            status = EvaluationStatus.UNCERTAIN
        else:
            status = EvaluationStatus.ELIGIBLE

        if missing:
            expected = conservative = None
        else:
            expected = sum(item.weighted_lower + (
                item.weight_fraction * (item.score.upper - item.score.lower) / 2
            ) for item in contributions)
            conservative = sum(item.weighted_lower for item in contributions)

        return AlternativeEvaluation(
            alternative_id=alternative.id,
            label=alternative.label,
            status=status,
            expected_score=expected,
            conservative_score=conservative,
            contributions=tuple(contributions),
            missing_criteria=missing,
            failed_constraints=tuple(failed),
            uncertain_constraints=tuple(uncertain),
        )
