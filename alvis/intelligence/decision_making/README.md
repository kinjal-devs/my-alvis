# Decision-making

A deterministic, explainable decision-evaluation baseline for the intelligence systems layer.

## Included

- Explicit alternatives and weighted evaluation criteria.
- Normalized score intervals in the range [0, 1], so estimates can express uncertainty.
- Optional hard minimums for non-negotiable criteria.
- Weighted expected and conservative scores, with per-criterion contributions.
- Hard-constraint rejection and explicit reporting of uncertain constraints.
- Missing information is not silently converted to zero.
- Explicit outcomes: selected, tied, needs information, and no valid alternative.
- A short explanation and structured evaluation record for every alternative.

## Quick start

    from alvis.intelligence.decision_making import (
        Alternative, Assessment, Criterion, DecisionEngine,
        DecisionProblem, ScoreRange,
    )

    problem = DecisionProblem(
        objective="Choose a reliable option",
        criteria=(
            Criterion("reliability", weight=2, hard_minimum=0.8),
            Criterion("cost", weight=1),
        ),
        alternatives=(
            Alternative("Option A", (
                Assessment("reliability", ScoreRange(0.9, 0.95)),
                Assessment("cost", ScoreRange(0.6, 0.7)),
            ), id="a"),
            Alternative("Option B", (
                Assessment("reliability", ScoreRange(0.85, 0.9)),
                Assessment("cost", ScoreRange(0.8, 0.9)),
            ), id="b"),
        ),
    )
    result = DecisionEngine().evaluate(problem)
    print(result.outcome, result.selected_alternative_id)
    print(result.explanation)

## Evaluation policy

- Every score is a normalized estimate between 0 and 1.
- Criterion weights must be positive; the engine normalizes them by their sum.
- A hard minimum is checked against the score's lower bound. An interval entirely below the minimum rejects an alternative; an interval crossing the minimum is uncertain.
- A complete, feasible alternative receives a weighted expected score (interval midpoint) and a weighted conservative score (lower bounds).
- Selection uses the highest conservative score. A tie within the configured tolerance is reported rather than broken arbitrarily.
- If any potentially viable alternative is incomplete or has an uncertain hard constraint, the engine requests more information instead of pretending the comparison is complete. Alternatives already rejected by a hard constraint do not block a decision.
- The engine does not invent assessments, infer preferences, or decide which criteria matter.

## Boundaries

This component evaluates alternatives supplied by another system. It does not generate candidate options, choose criteria or weights, establish facts, create task plans, or execute actions. Scores and criteria are inputs and should be grounded in trustworthy evidence by upstream systems. It is a deterministic decision baseline, not a learned value model or a guarantee of objectively correct choices.

## Tests

    python -m unittest discover -s alvis/intelligence/decision_making/tests -v

## Acceptance checklist

- [x] Validated alternatives, criteria, weights, score intervals, and assessment references.
- [x] Weighted expected and conservative scoring with traceable contributions.
- [x] Hard constraints evaluated separately from weighted preferences.
- [x] Missing and uncertain information surfaced explicitly.
- [x] Ties and no-valid-option outcomes handled without arbitrary selection.
- [x] Unit tests for scoring, constraints, uncertainty, ties, and validation.
- [x] Python 3.11–3.13 CI.
