"""Chapter 2 — structured proposal / authorization / execution teaching fixture.

This does not execute arbitrary untrusted code and is not a security guarantee.
Run from project root: python code/ch02_action_boundary.py
"""
from dataclasses import dataclass
from typing import Optional, Tuple


@dataclass(frozen=True)
class Task:
    task_id: str
    values: Tuple[int, ...]
    minimum: int


def independent_expected(task: Task):
    return sorted({x for x in task.values if x >= task.minimum})


def authorized(task: Task, proposal: dict) -> bool:
    return (
        proposal.get("operation") == "filter_sort_unique"
        and type(proposal.get("minimum")) is int
        and proposal["minimum"] == task.minimum
    )


def execute(task: Task, proposal: dict):
    """Only invoke after authorization; fixed operation from an allowlist."""
    return sorted({x for x in task.values if x >= proposal["minimum"]})


def run(task: Task, proposal: dict):
    ledger = {
        "task_id": task.task_id,
        "task_rule": task.minimum,
        "proposal": proposal.copy(),
        "authorized": False,
        "executed": False,
        "output": None,
        "verdict": "unresolved",
    }
    ledger["authorized"] = authorized(task, proposal)
    if not ledger["authorized"]:
        ledger["verdict"] = "rejected_before_execution"
        return ledger
    output = execute(task, proposal)
    ledger["executed"] = True
    ledger["output"] = output
    ledger["verdict"] = ("pass" if output == independent_expected(task)
                         else "fail")
    return ledger


def run_tests():
    task = Task("list-task-001", (4, 1, 4, 3, 2), 2)
    bad = {"operation": "filter_sort_unique", "minimum": 3}
    good = {"operation": "filter_sort_unique", "minimum": 2}
    bad_result = run(task, bad)
    good_result = run(task, good)
    assert not bad_result["executed"]
    assert bad_result["verdict"] == "rejected_before_execution"
    assert good_result["authorized"]
    assert good_result["executed"]
    assert good_result["output"] == [2, 3, 4]
    assert good_result["verdict"] == "pass"
    # A misleading operation cannot call arbitrary functionality.
    assert run(task, {"operation": "delete_files", "minimum": 2})["executed"] is False
    # Reject booleans (subclasses of int in Python) and missing fields.
    assert run(task, {"operation": "filter_sort_unique", "minimum": True})["executed"] is False
    assert run(task, {"operation": "filter_sort_unique"})["executed"] is False
    return bad_result, good_result


if __name__ == "__main__":
    bad, good = run_tests()
    print("Chapter 2 teaching fixture: proposal gate and independent output checks passed")
    print("Bad proposal verdict:", bad["verdict"])
    print("Good proposal result:", good["output"])
