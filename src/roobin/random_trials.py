"""Repeated comparisons with uniform random holdouts of observed targets."""

from collections.abc import Sequence

import numpy as np
import pandas as pd

from .suitability import _numeric_column, assess_suitability
from .trial import (
    _run_assessed_trial,
    _validate_baseline_args,
    _validate_baseline_group_col,
    _validate_pmm_donors,
)


def _validate_count(name, value, minimum):
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < minimum:
        raise ValueError(f"{name} must be an integer of at least {minimum}.")


def _record_trial(
    data, target, suitability, positions, k, trial_id, baseline, constant,
    baseline_group_col, target_col, pmm_donors, seed,
):
    trial = _run_assessed_trial(
        data, target, suitability, positions, k, baseline=baseline, constant=constant,
        baseline_group_col=baseline_group_col, target_col=target_col,
        pmm_donors=pmm_donors, seed=seed,
    )
    return {
        "trial_id": trial_id, "n_train": suitability["n_observed"] - len(positions),
        "n_hidden": len(positions), **trial,
    }


def run_random_trials(
    data: pd.DataFrame,
    target_col: str,
    predictor_cols: Sequence[str] | None = None,
    *,
    n_hidden: int,
    n_trials: int,
    seed: int,
    k: int = 5,
    baseline: str = "median",
    constant: float | None = None,
    baseline_group_col: str | None = None,
    pmm_donors: int = 5,
) -> dict:
    """Sample n_hidden observed row positions without replacement per trial.

    Supply the same data in the same row order and reuse the recorded settings
    to replay a run. Rows may recur across trials. An infeasible holdout returns
    insufficient_data and zero trials. Invalid settings raise ValueError.
    """
    _validate_count("n_hidden", n_hidden, 1)
    _validate_count("n_trials", n_trials, 1)
    _validate_count("seed", seed, 0)
    baseline, constant = _validate_baseline_args(baseline, constant)
    baseline_group_col = _validate_baseline_group_col(
        data, target_col, baseline, baseline_group_col,
    )
    pmm_donors = _validate_pmm_donors(pmm_donors)

    suitability = assess_suitability(
        data, target_col, predictor_cols, k=k, baseline=baseline, pmm_donors=pmm_donors,
    )
    settings = {
        "target_col": target_col, "predictor_cols": list(suitability["predictors"]),
        "n_hidden": int(n_hidden), "n_trials": int(n_trials), "seed": int(seed), "k": int(k),
        "baseline": baseline, "constant": constant, "baseline_group_col": baseline_group_col,
        "pmm_donors": pmm_donors,
    }
    report = {"scenario": "uniform_random", "settings": settings, "suitability": suitability, "trials": []}
    n_observed = suitability["n_observed"]
    if n_hidden >= n_observed:
        return {
            **report, "status": "insufficient_data",
            "reason": f"Cannot hide {n_hidden} of {n_observed} observed targets and retain a training row.",
        }

    target = _numeric_column(data, target_col)
    observed_positions = np.flatnonzero(~np.isnan(target))
    rng = np.random.default_rng(int(seed))
    for trial_id in range(1, int(n_trials) + 1):
        positions = rng.choice(observed_positions, size=int(n_hidden), replace=False)
        report["trials"].append(
            _record_trial(
                data, target, suitability, positions, k, trial_id, baseline, constant,
                baseline_group_col, target_col, pmm_donors, int(seed),
            )
        )
    return {**report, "status": "completed"}


def run_group_stress_trials(
    data: pd.DataFrame,
    target_col: str,
    predictor_cols: Sequence[str] | None = None,
    *,
    group_col: str,
    group_value,
    n_group_hidden: int,
    n_hidden: int,
    n_trials: int,
    seed: int,
    k: int = 5,
    baseline: str = "median",
    constant: float | None = None,
    baseline_group_col: str | None = None,
    pmm_donors: int = 5,
) -> dict:
    """Compare uniform holdouts with matched-size holdouts enriched for one group.

    Group membership is equality to a single nonmissing value. Missing group
    labels belong to the complement. n_group_hidden is an exact count per
    trial. If enrichment is infeasible, the uniform results are still returned.
    baseline_group_col is independent of group_col when both are set.
    """
    if not isinstance(data, pd.DataFrame):
        raise ValueError("Supply a pandas DataFrame.")
    _validate_count("n_hidden", n_hidden, 1)
    if group_col == target_col:
        raise ValueError("The grouping column must differ from the target.")
    if group_col not in data or not isinstance(data[group_col], pd.Series):
        raise ValueError("group_col must identify a single existing column.")
    if not pd.api.types.is_scalar(group_value) or pd.isna(group_value):
        raise ValueError("group_value must be a nonmissing scalar.")
    _validate_count("n_group_hidden", n_group_hidden, 0)
    if n_group_hidden > n_hidden:
        raise ValueError("n_group_hidden must be between zero and n_hidden.")

    random = run_random_trials(
        data, target_col, predictor_cols, n_hidden=n_hidden, n_trials=n_trials, seed=seed, k=k,
        baseline=baseline, constant=constant, baseline_group_col=baseline_group_col,
        pmm_donors=pmm_donors,
    )
    settings = {**random["settings"], "group_col": group_col, "group_value": group_value,
                "n_group_hidden": int(n_group_hidden)}
    member = data[group_col].eq(group_value).fillna(False).to_numpy(dtype=bool)
    target = _numeric_column(data, target_col)
    observed = ~np.isnan(target)
    inside = np.flatnonzero(observed & member)
    outside = np.flatnonzero(observed & ~member)
    requested_in = int(n_group_hidden)
    requested_out = int(n_hidden) - requested_in
    stress = {
        "scenario": "group_stress", "trials": [],
        "assumption": f"Simulate more gaps among rows where {group_col} equals {group_value!r}.",
        "available": {"inside": len(inside), "outside": len(outside)},
        "requested": {"inside": requested_in, "outside": requested_out},
    }
    result = {"settings": settings, "uniform_random": random, "group_stress": stress}
    for trial in random["trials"]:
        count = int(member[trial["hidden_positions"]].sum())
        trial["group_counts"] = {"inside": count, "outside": int(n_hidden) - count}

    if random["status"] != "completed":
        reason = random["reason"]
    elif requested_in > len(inside):
        reason = f"Inside the group, requested {requested_in} but only {len(inside)} observed targets are available."
    elif requested_out > len(outside):
        reason = f"Outside the group, requested {requested_out} but only {len(outside)} observed targets are available."
    elif requested_in * (len(inside) + len(outside)) <= int(n_hidden) * len(inside):
        reason = "The requested group share does not exceed its share among observed targets."
    else:
        reason = None
    if reason:
        stress.update(status="skipped", reason=reason)
        return result

    baseline = random["settings"]["baseline"]
    constant = random["settings"]["constant"]
    baseline_group_col = random["settings"]["baseline_group_col"]
    pmm_donors = random["settings"]["pmm_donors"]
    rng = np.random.default_rng(np.random.SeedSequence(int(seed), spawn_key=(1,)))
    for trial in random["trials"]:
        positions = np.concatenate((rng.choice(inside, requested_in, replace=False),
                                    rng.choice(outside, requested_out, replace=False)))
        rng.shuffle(positions)
        record = _record_trial(
            data, target, random["suitability"], positions, k, trial["trial_id"],
            baseline, constant, baseline_group_col, target_col, pmm_donors, int(seed),
        )
        count = int(member[positions].sum())
        record["group_counts"] = {"inside": count, "outside": len(positions) - count}
        stress["trials"].append(record)
    stress["status"] = "completed"
    return result
