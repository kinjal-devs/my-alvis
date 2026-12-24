"""Deterministic dependency-aware planning and progress tracking."""
from __future__ import annotations
from .models import Goal, Plan, PlanProgress, PlanStep, StepStatus

class PlanningEngine:
    """Validate plans, expose executable order, and track step state.

    The engine only describes and tracks tasks. It never executes step payloads,
    calls tools, or performs external side effects.
    """
    def __init__(self, plan: Plan) -> None:
        if not isinstance(plan, Plan):
            raise TypeError("plan must be a Plan.")
        self.plan = plan
        self._steps = {step.id: step for step in plan.steps}
        self._statuses = {step.id: StepStatus.PENDING for step in plan.steps}

    @classmethod
    def create(cls, goal: Goal, steps: tuple[PlanStep, ...] | list[PlanStep],
               *, constraints: tuple[str, ...] = ()) -> "PlanningEngine":
        return cls(Plan(goal=goal, steps=tuple(steps), constraints=constraints))

    @property
    def statuses(self) -> dict[str, StepStatus]:
        return dict(self._statuses)

    def topological_order(self) -> tuple[str, ...]:
        """Return a stable dependency-first order, preserving input order on ties."""
        ordered: list[str] = []
        remaining = list(self.plan.steps)
        completed: set[str] = set()
        while remaining:
            ready = [step for step in remaining if set(step.depends_on).issubset(completed)]
            if not ready:
                raise RuntimeError("validated plan unexpectedly became cyclic.")
            for step in ready:
                ordered.append(step.id)
                completed.add(step.id)
                remaining.remove(step)
        return tuple(ordered)

    def ready_steps(self) -> tuple[PlanStep, ...]:
        return tuple(
            step for step in self.plan.steps
            if self._statuses[step.id] == StepStatus.PENDING
            and all(self._statuses[item] == StepStatus.COMPLETED for item in step.depends_on)
        )

    def start(self, step_id: str) -> PlanStep:
        step = self._get_step(step_id)
        if self._statuses[step_id] != StepStatus.PENDING:
            raise ValueError(f"step {step_id!r} is not pending.")
        incomplete = [item for item in step.depends_on
                      if self._statuses[item] != StepStatus.COMPLETED]
        if incomplete:
            raise ValueError(f"step dependencies are not complete: {incomplete}.")
        self._statuses[step_id] = StepStatus.IN_PROGRESS
        return step

    def complete(self, step_id: str) -> PlanStep:
        step = self._get_step(step_id)
        if self._statuses[step_id] != StepStatus.IN_PROGRESS:
            raise ValueError("only an in-progress step can be completed.")
        self._statuses[step_id] = StepStatus.COMPLETED
        return step

    def block(self, step_id: str) -> PlanStep:
        step = self._get_step(step_id)
        if self._statuses[step_id] not in (StepStatus.PENDING, StepStatus.IN_PROGRESS):
            raise ValueError("only pending or in-progress steps can be blocked.")
        self._statuses[step_id] = StepStatus.BLOCKED
        return step

    def fail(self, step_id: str) -> PlanStep:
        step = self._get_step(step_id)
        if self._statuses[step_id] != StepStatus.IN_PROGRESS:
            raise ValueError("only an in-progress step can fail.")
        self._statuses[step_id] = StepStatus.FAILED
        return step

    def skip(self, step_id: str) -> PlanStep:
        step = self._get_step(step_id)
        if self._statuses[step_id] != StepStatus.PENDING:
            raise ValueError("only a pending step can be skipped.")
        if any(self._statuses[item] != StepStatus.COMPLETED for item in step.depends_on):
            raise ValueError("a step can only be skipped after its dependencies complete.")
        self._statuses[step_id] = StepStatus.SKIPPED
        return step

    def progress(self) -> PlanProgress:
        ready = tuple(step.id for step in self.ready_steps())
        completed = sum(status == StepStatus.COMPLETED for status in self._statuses.values())
        all_done = all(status in (StepStatus.COMPLETED, StepStatus.SKIPPED)
                       for status in self._statuses.values())
        return PlanProgress(plan_id=self.plan.id, statuses=self.statuses,
                            ready_step_ids=ready, completed_count=completed,
                            total_steps=len(self._steps), complete=all_done)

    def _get_step(self, step_id: str) -> PlanStep:
        if not isinstance(step_id, str) or step_id not in self._steps:
            raise KeyError(f"unknown plan step: {step_id!r}")
        return self._steps[step_id]
