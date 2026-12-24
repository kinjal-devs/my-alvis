# Planning

A deterministic, dependency-aware planning baseline for the intelligence systems layer.

## Included

- Structured goals with optional success criteria.
- Task steps with descriptions, rationale, dependencies, optional cost estimates, and JSON-compatible payload metadata.
- Validation of duplicate IDs, missing dependencies, and dependency cycles.
- Stable topological ordering.
- Ready-step selection based on completed prerequisites.
- Explicit lifecycle transitions: pending, in progress, completed, blocked, failed, and skipped.
- Progress summaries for monitoring plan completion.

## Quick start

    from alvis.intelligence.planning import Goal, PlanStep, PlanningEngine

    planner = PlanningEngine.create(
        Goal("Prepare a report"),
        (
            PlanStep("Collect sources", id="collect"),
            PlanStep("Draft report", id="draft", depends_on=("collect",)),
            PlanStep("Review report", id="review", depends_on=("draft",)),
        ),
    )
    first = planner.ready_steps()[0]
    planner.start(first.id)
    planner.complete(first.id)
    next_steps = planner.ready_steps()

## Boundaries

The planner organizes an explicitly supplied task graph. It does not yet generate plans from natural language, estimate real-world duration reliably, optimize under complex constraints, or execute tools and external actions. Step payloads are descriptive JSON data only and are never evaluated or executed. Planning is distinct from reasoning (deriving facts) and decision-making (selecting among alternatives).

## Tests

    python -m unittest discover -s alvis/intelligence/planning/tests -v

## Acceptance checklist

- [x] Validated goals, steps, and payload metadata.
- [x] Dependency integrity and cycle detection.
- [x] Stable dependency-first ordering.
- [x] Ready-step detection and lifecycle transitions.
- [x] Blocked and failed tasks do not unlock dependent tasks.
- [x] Progress tracking and unit tests.
- [x] Python 3.11–3.13 CI.
