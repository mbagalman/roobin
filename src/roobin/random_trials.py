"""Repeated comparisons with uniform random holdouts of observed targets."""

from collections.abc import Sequence

import numpy as np
import pandas as pd

from .suitability import _numeric_column, assess_suitability
from .trial import _run_assessed_trial


def run_random_trials(
    data: pd.DataFrame,
    target_col: str,
    predictor_cols: Sequence[str] | None = None,
    *,
    n_hidden: int,
    n_trials: int,
    seed: int,
    k: int = 5,
) -> dict:
    """Sample n_hidden observed row positions without replacement per trial.

    Supply the same data in the same row order and reuse the recorded settings
    to replay a run. Rows may recur across trials. An infeasible holdout returns
    insufficient_data and zero trials. Invalid settings raise ValueError.
    """
    for name, value, minimum in (("n_hidden", n_hidden, 1), ("n_trials", n_trials, 1), ("seed", seed, 0)):
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < minimum:
            raise ValueError(f"{name} must be an integer of at least {minimum}.")

    suitability = assess_suitability(data, target_col, predictor_cols, k=k)
    settings = {
        "target_col": target_col, "predictor_cols": list(suitability["predictors"]),
        "n_hidden": int(n_hidden), "n_trials": int(n_trials), "seed": int(seed), "k": int(k),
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
        trial = _run_assessed_trial(data, target, suitability, positions, k)
        report["trials"].append({
            "trial_id": trial_id, "n_train": n_observed - int(n_hidden),
            "n_hidden": int(n_hidden), **trial,
        })
    return {**report, "status": "completed"}
