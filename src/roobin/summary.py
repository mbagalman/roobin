"""Scenario-level summaries of completed holdout scores."""

from numbers import Real

import numpy as np


def _median(values):
    return float(np.median(values)) if values else None


def _summarize_scenario(scenario, threshold):
    trials = scenario["trials"]
    methods = {}
    candidates = {}
    for name in ("median", "linear_regression", "knn"):
        errors = []
        distances = []
        gains = []
        distance_gains = []
        for trial in trials:
            score = trial["methods"][name]
            if score["status"] != "completed":
                continue
            errors.append(score["mae"])
            distance = score.get("wasserstein_distance")
            if distance is not None:
                distances.append(distance)
            baseline = trial["methods"]["median"]
            if name == "median" or baseline["status"] != "completed":
                continue
            gains.append(baseline["mae"] - score["mae"])
            baseline_distance = baseline.get("wasserstein_distance")
            if distance is not None and baseline_distance is not None:
                distance_gains.append(baseline_distance - distance)

        methods[name] = {
            "n_completed": len(errors), "n_attempted": len(trials),
            "median_mae": _median(errors),
            "median_wasserstein_distance": _median(distances),
            "n_wasserstein": len(distances),
        }
        if name == "median":
            continue
        paired = np.asarray(gains)
        quartiles = None
        if gains:
            q25, q75 = np.quantile(paired, [0.25, 0.75], method="linear")
            quartiles = (float(q25), float(q75))
        candidates[name] = {
            "n_completed_pairs": len(gains), "n_attempted": len(trials),
            "median_paired_gain": _median(gains), "gain_quartiles": quartiles,
            "win_fraction": float(np.mean(paired > 0)) if gains else None,
            "fraction_exceeding_threshold": (
                float(np.mean(paired > threshold)) if gains and threshold is not None else None
            ),
            "median_paired_wasserstein_gain": _median(distance_gains),
            "n_wasserstein_pairs": len(distance_gains),
        }
    return {
        "status": scenario["status"], "reason": scenario.get("reason"),
        "methods": methods, "candidates": candidates,
    }


def summarize_trials(report: dict, *, threshold: float | None = None) -> dict:
    """Summarize a random or group-stress run using only its recorded scores.

    Positive paired gains favor the candidate. Ties count toward the denominator.
    Missing metrics (including distances in older reports) have zero coverage
    and a None summary when no usable values exist.
    """
    if threshold is not None:
        if isinstance(threshold, bool) or not isinstance(threshold, Real):
            raise ValueError("threshold must be a finite nonnegative number in target units.")
        threshold = float(threshold)
        if not np.isfinite(threshold) or threshold < 0:
            raise ValueError("threshold must be a finite nonnegative number in target units.")
    if "group_stress" in report:
        uniform = report["uniform_random"]
        scenarios = [uniform, report["group_stress"]]
    else:
        uniform = report
        scenarios = [uniform]
    return {
        "target_missing_fraction": uniform["suitability"]["missing_fraction"],
        "threshold": threshold,
        "scenarios": {s["scenario"]: _summarize_scenario(s, threshold) for s in scenarios},
    }
