"""Validated planning data structures."""
from __future__ import annotations
from dataclasses import dataclass, field
from enum import Enum
from math import isfinite
from typing import Any
from uuid import uuid4

def _nonempty(value: str, name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string.")

def _json_value(value: Any, depth: int = 0) -> None:
    if depth > 10:
        raise ValueError("step payload nesting exceeds supported depth.")
    if value is None or isinstance(value, (str, bool, int)):
        return
    if isinstance(value, float):
        if value != value or value in (float("inf"), float("-inf")):
            raise ValueError("step payload numbers must be finite.")
        return
    if isinstance(value, list):
        for item in value:
            _json_value(item, depth + 1)
        return
    if isinstance(value, dict):
        if not all(isinstance(key, str) for key in value):
            raise TypeError("step payload keys must be strings.")
        for item in value.values():
            _json_value(item, depth + 1)
        return
    raise TypeError("step payload must contain JSON-compatible values.")

class StepStatus(str, Enum):
    PENDING = "pending"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    BLOCKED = "blocked"
    FAILED = "failed"
    SKIPPED = "skipped"

@dataclass(frozen=True)
class Goal:
    description: str
    id: str = field(default_factory=lambda: str(uuid4()))
    success_criteria: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _nonempty(self.description, "goal description")
        _nonempty(self.id, "goal id")
        if not all(isinstance(item, str) and item.strip() for item in self.success_criteria):
            raise ValueError("success criteria must be non-empty strings.")

@dataclass(frozen=True)
class PlanStep:
    """A proposed task, not executable code or an external action."""
    description: str
    id: str = field(default_factory=lambda: str(uuid4()))
    depends_on: tuple[str, ...] = ()
    rationale: str = ""
    estimated_cost: float | None = None
    payload: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _nonempty(self.description, "step description")
        _nonempty(self.id, "step id")
        if not all(isinstance(item, str) and item.strip() for item in self.depends_on):
            raise ValueError("dependency IDs must be non-empty strings.")
        if len(self.depends_on) != len(set(self.depends_on)):
            raise ValueError("a step cannot repeat a dependency.")
        if self.id in self.depends_on:
            raise ValueError("a step cannot depend on itself.")
        if not isinstance(self.rationale, str):
            raise TypeError("rationale must be a string.")
        if self.estimated_cost is not None:
            if isinstance(self.estimated_cost, bool) or not isinstance(self.estimated_cost, (int, float)):
                raise TypeError("estimated_cost must be a number or None.")
            if not isfinite(self.estimated_cost) or self.estimated_cost < 0:
                raise ValueError("estimated_cost must be finite and non-negative.")
        if not isinstance(self.payload, dict):
            raise TypeError("payload must be a dictionary.")
        _json_value(self.payload)

@dataclass(frozen=True)
class Plan:
    goal: Goal
    steps: tuple[PlanStep, ...]
    id: str = field(default_factory=lambda: str(uuid4()))
    constraints: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.goal, Goal):
            raise TypeError("goal must be a Goal.")
        _nonempty(self.id, "plan id")
        if not self.steps or not all(isinstance(step, PlanStep) for step in self.steps):
            raise ValueError("a plan must contain at least one PlanStep.")
        ids = [step.id for step in self.steps]
        if len(ids) != len(set(ids)):
            raise ValueError("step IDs must be unique.")
        if not all(isinstance(item, str) and item.strip() for item in self.constraints):
            raise ValueError("constraints must be non-empty strings.")
        known = set(ids)
        for step in self.steps:
            missing = set(step.depends_on) - known
            if missing:
                raise ValueError(f"step {step.id!r} has unknown dependencies: {sorted(missing)}.")
        _validate_acyclic(self.steps)

def _validate_acyclic(steps: tuple[PlanStep, ...]) -> None:
    dependencies = {step.id: step.depends_on for step in steps}
    visiting: set[str] = set()
    visited: set[str] = set()
    def visit(step_id: str) -> None:
        if step_id in visiting:
            raise ValueError("plan dependencies contain a cycle.")
        if step_id in visited:
            return
        visiting.add(step_id)
        for dependency in dependencies[step_id]:
            visit(dependency)
        visiting.remove(step_id)
        visited.add(step_id)
    for step in dependencies:
        visit(step)

@dataclass(frozen=True)
class PlanProgress:
    plan_id: str
    statuses: dict[str, StepStatus]
    ready_step_ids: tuple[str, ...]
    completed_count: int
    total_steps: int
    complete: bool
