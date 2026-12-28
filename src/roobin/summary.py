"""Scenario-level summaries of completed holdout scores."""

from numbers import Real

import numpy as np

from .trial import _CANDIDATE_METHODS, _CANDIDATE_ORDER


def _median(values):
    return float(np.median(values)) if values else None


def _baseline_name(report, scenarios):
    settings = report.get("settings") or {}
    if settings.get("baseline") is not None:
        return settings["baseline"]
    for scenario in scenarios:
        for trial in scenario.get("trials") or []:
            if trial.get("baseline") is not None:
                return trial["baseline"]
            methods = trial.get("methods") or {}
            for name in methods:
                if name not in _CANDIDATE_METHODS:
                    return name
    return "median"


def _summarize_scenario(scenario, threshold, baseline):
    trials = scenario["trials"]
    methods = {}
    candidates = {}
    method_names = (baseline, *_CANDIDATE_ORDER)
    for name in method_names:
        errors = []
        distances = []
        gains = []
        distance_gains = []
        for trial in trials:
            score = trial["methods"].get(name)
            if score is None or score["status"] != "completed":
                continue
            errors.append(score["mae"])
            distance = score.get("wasserstein_distance")
            if distance is not None:
                distances.append(distance)
            baseline_score = trial["methods"][baseline]
            if name == baseline or baseline_score["status"] != "completed":
                continue
            gains.append(baseline_score["mae"] - score["mae"])
            baseline_distance = baseline_score.get("wasserstein_distance")
            if distance is not None and baseline_distance is not None:
                distance_gains.append(baseline_distance - distance)

        methods[name] = {
            "n_completed": len(errors), "n_attempted": len(trials),
            "median_mae": _median(errors),
            "median_wasserstein_distance": _median(distances),
            "n_wasserstein": len(distances),
        }
        if name == baseline:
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
        "baseline": baseline, "methods": methods, "candidates": candidates,
    }


def summarize_trials(report: dict, *, threshold: float | None = None) -> dict:
    """Summarize a random or group-stress run using only its recorded scores.

    Positive paired gains favor the candidate over the selected simple baseline.
    Ties count toward the denominator. Missing metrics (including distances in
    older reports) have zero coverage and a None summary when no usable values exist.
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
    baseline = _baseline_name(report, scenarios)
    return {
        "target_missing_fraction": uniform["suitability"]["missing_fraction"],
        "threshold": threshold,
        "baseline": baseline,
        "scenarios": {
            s["scenario"]: _summarize_scenario(s, threshold, baseline) for s in scenarios
        },
    }
