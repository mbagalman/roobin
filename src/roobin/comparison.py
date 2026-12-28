"""One-call comparison and interpretation of simulated target gaps."""

from collections import Counter
from collections.abc import Sequence
from math import isclose

import pandas as pd

from .random_trials import run_group_stress_trials, run_random_trials
from .summary import summarize_trials


_NAMES = {
    "median": "median imputation",
    "mean": "mean imputation",
    "constant": "constant fill",
    "group_median": "group-wise median imputation",
    "group_mean": "group-wise mean imputation",
    "linear_regression": "linear regression",
    "knn": "KNN",
    "pmm": "predictive mean matching",
}


def _ranking(gains):
    """Order by typical paired improvement over the baseline, grouping numeric ties."""
    groups = []
    for method in sorted(gains, key=gains.get, reverse=True):
        if groups and isclose(gains[method], gains[groups[-1][0]], rel_tol=1e-12, abs_tol=1e-12):
            groups[-1].append(method)
        else:
            groups.append([method])
    return [sorted(group) for group in groups]


def _describe_scenario(raw, summary, threshold, baseline):
    lines = []
    baseline_name = _NAMES[baseline]
    if raw.get("assumption"):
        lines.append(raw["assumption"])
    if raw["status"] != "completed":
        lines.append(raw["reason"])
        return lines, {}

    accuracy = {baseline: 0.0}
    distribution = {baseline: 0.0}
    for name, candidate in summary["candidates"].items():
        method = _NAMES[name]
        completed = candidate["n_completed_pairs"]
        attempted = candidate["n_attempted"]
        if completed < attempted:
            reasons = Counter(
                t["methods"][name]["reason"] for t in raw["trials"]
                if t["methods"][name]["status"] == "skipped"
            )
            for reason, count in reasons.items():
                lines.append(f"{method} skipped {count} of {attempted} trials. {reason}")
        if not completed:
            continue
        gain = candidate["median_paired_gain"]
        distance = candidate["median_paired_wasserstein_gain"]
        low, high = candidate["gain_quartiles"]
        lines.append(
            f"{method} completed {completed}/{attempted} pairs. Its typical MAE gain over "
            f"{baseline_name} was {gain:.4g} target units (middle 50% from {low:.4g} to "
            f"{high:.4g}). It won {candidate['win_fraction']:.1%} of pairs. Its typical "
            f"Wasserstein gain was {distance:.4g} target units."
        )
        if threshold is not None:
            lines.append(f"{method} exceeded the {threshold:.4g}-unit MAE threshold in "
                         f"{candidate['fraction_exceeding_threshold']:.1%} of completed pairs.")
        if completed == attempted:
            accuracy[name] = gain
            distribution[name] = distance
        else:
            lines.append(f"Coverage was incomplete for {method}. Its scores describe only those pairs.")

    if len(accuracy) == 1:
        lines.append(
            f"Insufficient comparable evidence to recommend an alternative to {baseline_name} "
            "across all trials."
        )
        return lines, {}
    rankings = {"MAE": _ranking(accuracy), "Wasserstein": _ranking(distribution)}
    for metric, groups in rankings.items():
        order = " then ".join(" tied with ".join(_NAMES[n] for n in group) for group in groups)
        lines.append(f"By {metric}, the order from highest typical gain is {order}.")
    if rankings["MAE"][0] != rankings["Wasserstein"][0]:
        lines.append("The leading methods differ for point accuracy and preservation of the held-out distribution.")
    else:
        lines.append("Both measures favor the same leading method or methods.")
    if threshold is None:
        lines.append("Use the gain and its spread to judge whether the added complexity is worthwhile in your target’s units.")
    elif max(accuracy.values()) <= threshold:
        lines.append(
            f"Keep {baseline_name} for point accuracy. No fully evaluated candidate’s typical "
            "gain exceeded your threshold."
        )
    elif baseline in rankings["MAE"][0]:
        lines.append(
            f"Keep {baseline_name} for point accuracy. It is tied for the lead within numerical precision."
        )
    else:
        leaders = " and ".join(_NAMES[n] for n in rankings["MAE"][0])
        lines.append(f"For point accuracy, consider {leaders}. The leading typical gain exceeded your threshold.")
    return lines, rankings


def compare(
    data: pd.DataFrame, target_col: str, predictor_cols: Sequence[str] | None = None, *,
    n_hidden: int, n_trials: int, seed: int, k: int = 5, threshold: float | None = None,
    baseline: str = "median", constant: float | None = None,
    baseline_group_col: str | None = None, pmm_donors: int = 5,
    group_col: str | None = None, group_value=None, n_group_hidden: int | None = None,
) -> dict:
    """Run uniform trials and an optional matched-size group stress test.

    Rankings use typical paired gains versus the selected simple baseline on fully
    covered methods. Returned settings can be passed to compare again with the same
    data and row order.
    """
    options = dict(
        n_hidden=n_hidden, n_trials=n_trials, seed=seed, k=k,
        baseline=baseline, constant=constant, baseline_group_col=baseline_group_col,
        pmm_donors=pmm_donors,
    )
    if group_col is None:
        if group_value is not None or n_group_hidden is not None:
            raise ValueError("Specify group_col to run a group stress test.")
        run = run_random_trials(data, target_col, predictor_cols, **options)
        scenarios = {"uniform_random": run}
    else:
        run = run_group_stress_trials(data, target_col, predictor_cols, group_col=group_col,
                                      group_value=group_value, n_group_hidden=n_group_hidden, **options)
        scenarios = {name: run[name] for name in ("uniform_random", "group_stress")}
    summary = summarize_trials(run, threshold=threshold)
    baseline = summary["baseline"]
    suitability = scenarios["uniform_random"]["suitability"]
    fraction = suitability["missing_fraction"]
    rate = f"{fraction:.1%} missing" if fraction is not None else "no rows to estimate a rate"
    lines = [f"{target_col} has {suitability['n_observed']} observed and {suitability['n_missing']} missing ({rate}). "
             "These comparisons score simulated gaps in observed values."]
    for predictor, detail in suitability["predictors"].items():
        if detail["reason"]:
            lines.append(f"Predictor {predictor!r} was excluded. {detail['reason']}")
    if baseline_group_col is not None:
        lines.append(
            f"The simple baseline is {_NAMES[baseline]} within {baseline_group_col!r}. "
            "Groups with no training rows fall back to the overall training statistic."
        )
        if group_col is not None and group_col != baseline_group_col:
            lines.append(
                f"Group-stress masking uses {group_col!r}; baseline grouping uses "
                f"{baseline_group_col!r}."
            )
        elif group_col is not None:
            lines.append(
                f"Group-stress masking and the baseline grouping both use {group_col!r}."
            )
    lines.append(
        "Positive gains mean lower error or closer agreement with the held-out distribution "
        f"than {_NAMES[baseline]}."
    )
    rankings = {}
    for name, raw in scenarios.items():
        detail, ranks = _describe_scenario(
            raw, summary["scenarios"][name], summary["threshold"], baseline,
        )
        lines.append("\n" + name.replace("_", " ").capitalize() + "\n" + "\n".join(detail))
        rankings[name] = ranks
    if "group_stress" in scenarios:
        uniform, stress = rankings["uniform_random"], rankings["group_stress"]
        if uniform and stress:
            for metric in uniform:
                left, right = uniform[metric], stress[metric]
                if {n for g in left for n in g} != {n for g in right for n in g}:
                    lines.append(f"Method coverage for {metric} differs across masking scenarios.")
                else:
                    change = "stayed the same" if left == right else "changed"
                    lines.append(f"The {metric} ranking {change} under group masking.")
        else:
            lines.append("The available pairs are insufficient to compare rankings across masking scenarios.")
    return {
        "settings": {**run["settings"], "threshold": summary["threshold"]},
        "suitability": suitability, "scenarios": scenarios, "summary": summary,
        "rankings": rankings, "report": "\n".join(lines),
    }
