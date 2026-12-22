"""Chapter 1 — deterministic teaching fixture, not a model evaluation.

Run from project root: python code/ch01_evidence_contract.py
"""
from math import isfinite


def _validate(scores, budget):
    if type(budget) is not int or budget < 1:
        raise ValueError("budget must be a positive integer")
    if any(not isfinite(v) for v in scores):
        raise ValueError("scores must be finite")


def candidate(scores, budget):
    _validate(scores, budget)
    return max(scores[:budget], default=None)


def independent_reference(scores, budget):
    _validate(scores, budget)
    best = None
    for index, score in enumerate(scores):
        if index >= budget:
            break
        if best is None or score > best:
            best = score
    return best


def run_tests():
    cases = [
        ([0.42, 0.55, 0.61, 0.95, 0.99], 3, 0.61),
        ([0.2, 0.85, 0.3], 2, 0.85),
        ([-3.0, -2.0, -4.0], 2, -2.0),
        ([], 3, None),
        ([0.7], 3, 0.7),
        ([0.2, 0.2, 0.5], 2, 0.2),
    ]
    for scores, budget, expected in cases:
        assert candidate(scores, budget) == expected
        assert independent_reference(scores, budget) == expected
    # Metamorphic check: append beyond an already exhausted budget.
    prefix = [0.42, 0.55, 0.61]
    assert candidate(prefix, 3) == candidate(prefix + [1000.0], 3)
    # Invalid inputs.
    for invalid_budget in (True, 0, -1, 1.5):
        try:
            candidate([1.0], invalid_budget)
        except ValueError:
            pass
        else:
            raise AssertionError(f"Accepted invalid budget {invalid_budget!r}")
    for scores in ([float("nan")], [float("inf")]):
        try:
            candidate(scores, 1)
        except ValueError:
            pass
        else:
            raise AssertionError("Accepted nonfinite scores")
    return len(cases)


if __name__ == "__main__":
    tested = run_tests()
    print(f"Chapter 1 teaching fixture: {tested} known-answer cases and boundary checks passed")
