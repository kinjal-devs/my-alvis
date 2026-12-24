"""Validated models for transparent, bounded decision-making."""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from math import isfinite
from uuid import uuid4


def _nonempty(value: str, name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string.")


def _unit_interval(value: float, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number.")
    if not isfinite(value) or not 0.0 <= value <= 1.0:
        raise ValueError(f"{name} must be finite and between 0 and 1.")


@dataclass(frozen=True)
class Criterion:
    """A weighted evaluation dimension; hard_minimum makes it mandatory."""
    name: str
    weight: float = 1.0
    hard_minimum: float | None = None
    description: str = ""

    def __post_init__(self) -> None:
        _nonempty(self.name, "criterion name")
        if isinstance(self.weight, bool) or not isinstance(self.weight, (int, float)):
            raise TypeError("criterion weight must be a number.")
        if not isfinite(self.weight) or self.weight <= 0:
            raise ValueError("criterion weight must be finite and positive.")
        if self.hard_minimum is not None:
            _unit_interval(self.hard_minimum, "hard_minimum")
        if not isinstance(self.description, str):
            raise TypeError("criterion description must be a string.")


@dataclass(frozen=True)
class ScoreRange:
    """A normalized score interval expressing an estimate and its uncertainty."""
    lower: float
    upper: float

    def __post_init__(self) -> None:
        _unit_interval(self.lower, "lower score")
        _unit_interval(self.upper, "upper score")
        if self.lower > self.upper:
            raise ValueError("score lower bound cannot exceed upper bound.")

    @property
    def midpoint(self) -> float:
        return (self.lower + self.upper) / 2.0


@dataclass(frozen=True)
class Assessment:
    criterion: str
    score: ScoreRange

    def __post_init__(self) -> None:
        _nonempty(self.criterion, "assessment criterion")
        if not isinstance(self.score, ScoreRange):
            raise TypeError("assessment score must be a ScoreRange.")


@dataclass(frozen=True)
class Alternative:
    """One candidate option and the scores available for it."""
    label: str
    assessments: tuple[Assessment, ...]
    id: str

    def __post_init__(self) -> None:
        _nonempty(self.label, "alternative label")
        _nonempty(self.id, "alternative id")
        if not isinstance(self.assessments, tuple) or not all(
            isinstance(item, Assessment) for item in self.assessments
        ):
            raise TypeError("assessments must be a tuple of Assessment objects.")
        names = [item.criterion for item in self.assessments]
        if len(names) != len(set(names)):
            raise ValueError("an alternative cannot assess a criterion more than once.")


@dataclass(frozen=True)
class DecisionProblem:
    """A finite set of alternatives evaluated against explicit criteria."""
    objective: str
    criteria: tuple[Criterion, ...]
    alternatives: tuple[Alternative, ...]
    id: str = field(default_factory=lambda: str(uuid4()))

    def __post_init__(self) -> None:
        _nonempty(self.objective, "decision objective")
        _nonempty(self.id, "decision id")
        if not isinstance(self.criteria, tuple) or not self.criteria or not all(
            isinstance(item, Criterion) for item in self.criteria
        ):
            raise ValueError("a decision needs at least one Criterion.")
        if not isinstance(self.alternatives, tuple) or not self.alternatives or not all(
            isinstance(item, Alternative) for item in self.alternatives
        ):
            raise ValueError("a decision needs at least one Alternative.")
        criterion_names = [item.name for item in self.criteria]
        if len(criterion_names) != len(set(criterion_names)):
            raise ValueError("criterion names must be unique.")
        alternative_ids = [item.id for item in self.alternatives]
        if len(alternative_ids) != len(set(alternative_ids)):
            raise ValueError("alternative IDs must be unique.")
        if not isfinite(sum(item.weight for item in self.criteria)):
            raise ValueError("sum of criterion weights must be finite.")
        known = set(criterion_names)
        for alternative in self.alternatives:
            unknown = {item.criterion for item in alternative.assessments} - known
            if unknown:
                raise ValueError(
                    f"alternative {alternative.id!r} has unknown criteria: {sorted(unknown)}."
                )


class EvaluationStatus(str, Enum):
    ELIGIBLE = "eligible"
    REJECTED = "rejected"
    INCOMPLETE = "incomplete"
    UNCERTAIN = "uncertain"


class DecisionOutcome(str, Enum):
    SELECTED = "selected"
    TIED = "tied"
    NEEDS_INFORMATION = "needs_information"
    NO_VALID_ALTERNATIVE = "no_valid_alternative"


@dataclass(frozen=True)
class CriterionContribution:
    criterion: str
    weight_fraction: float
    score: ScoreRange
    weighted_lower: float
    weighted_upper: float


@dataclass(frozen=True)
class AlternativeEvaluation:
    alternative_id: str
    label: str
    status: EvaluationStatus
    expected_score: float | None
    conservative_score: float | None
    contributions: tuple[CriterionContribution, ...]
    missing_criteria: tuple[str, ...] = ()
    failed_constraints: tuple[str, ...] = ()
    uncertain_constraints: tuple[str, ...] = ()


@dataclass(frozen=True)
class DecisionResult:
    decision_id: str
    objective: str
    outcome: DecisionOutcome
    selected_alternative_id: str | None
    tied_alternative_ids: tuple[str, ...]
    evaluations: tuple[AlternativeEvaluation, ...]
    unresolved_alternative_ids: tuple[str, ...]
    explanation: str
