"""Chapter 3 — constructed proxy mismatch and sampled safety requirement.

No deployed policy or robot is tested. Run from project root:
    python code/ch03_proxy_and_specification.py
"""


def proxy_reversal():
    policies = {
        "A": {"proxy_return": 2, "intended_return": 5},
        "B": {"proxy_return": 4, "intended_return": 3},
    }
    assert policies["B"]["proxy_return"] > policies["A"]["proxy_return"]
    assert policies["B"]["intended_return"] < policies["A"]["intended_return"]
    return policies


def classify_episode(goal_completed, displacement_samples_mm, limit_mm):
    if not displacement_samples_mm:
        return {"goal_completed": bool(goal_completed), "safety": "unresolved", "joint": "unresolved"}
    margins = [limit_mm - d for d in displacement_samples_mm]
    safe = all(m >= 0 for m in margins)
    label = ("safe_success" if goal_completed and safe
             else "unsafe_success" if goal_completed and not safe
             else "safe_failure" if safe
             else "unsafe_failure")
    return {
        "goal_completed": bool(goal_completed),
        "safety": "pass" if safe else "fail",
        "sampled_robustness_mm": min(margins),
        "joint": label,
    }


def continuous_margin_lower_bound(min_measured_margin_mm, error_mm, speed_bound_mm_per_s, max_gap_seconds):
    if error_mm < 0 or speed_bound_mm_per_s < 0 or max_gap_seconds < 0:
        raise ValueError("Allowances must be nonnegative")
    return min_measured_margin_mm - error_mm - speed_bound_mm_per_s * max_gap_seconds / 2


def run_tests():
    proxy_reversal()
    disp = [0, 1, 6, 4, 4]
    result = classify_episode(True, disp, 5)
    assert result["sampled_robustness_mm"] == -1
    assert result["joint"] == "unsafe_success"
    assert classify_episode(False, [0, 1, 2], 5)["joint"] == "safe_failure"
    assert classify_episode(True, [], 5)["joint"] == "unresolved"
    bound = continuous_margin_lower_bound(6, 2, 20, 0.2)
    assert bound == 2
    assert continuous_margin_lower_bound(6, 2, 20, 0.4) == 0
    return result


if __name__ == "__main__":
    result = run_tests()
    print("Chapter 3 teaching fixture: proxy and sampled-constraint checks passed")
    print("Constructed episode label:", result["joint"])
