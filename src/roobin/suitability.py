"""Dataset-level suitability for fixed-mask comparisons."""

from collections.abc import Sequence

import numpy as np
import pandas as pd
from pandas.api.types import is_bool_dtype, is_complex_dtype, is_numeric_dtype


def _numeric_column(data: pd.DataFrame, name: str) -> np.ndarray:
    if name not in data.columns:
        raise ValueError(f"Column {name!r} is missing from the dataframe.")
    column = data[name]
    if not isinstance(column, pd.Series):
        raise ValueError(f"Column name {name!r} must identify a single column.")
    dtype = column.dtype
    if dtype == object and column.isna().all():
        return np.full(len(column), np.nan)
    if not is_numeric_dtype(dtype) or is_bool_dtype(dtype) or is_complex_dtype(dtype):
        raise ValueError(f"Column {name!r} must contain real numeric values.")
    values = column.to_numpy(dtype=float, na_value=np.nan)
    if np.isinf(values).any():
        raise ValueError(f"Column {name!r} contains infinity.")
    return values


def _inspect_predictor(data, name, target_col, missing):
    details = {"available_on_missing_target": None, "fraction_available_on_missing_target": None}
    if name == target_col:
        return {**details, "reason": "The target cannot serve as its own predictor."}
    try:
        values = _numeric_column(data, name)
    except ValueError as exc:
        return {**details, "reason": str(exc)}

    gaps = np.isnan(values)
    available = int((missing & ~gaps).sum())
    details["available_on_missing_target"] = available
    if missing.any():
        details["fraction_available_on_missing_target"] = available / int(missing.sum())
    observed = values[~missing]
    if not np.isfinite(observed).any():
        reason = "No observed predictor values on observed-target rows."
    elif np.unique(observed[~np.isnan(observed)]).size < 2:
        reason = "Fewer than two distinct predictor values on observed-target rows."
    else:
        reason = None
    return {**details, "reason": reason}


def assess_suitability(
    data: pd.DataFrame, target_col: str, predictor_cols: Sequence[str] | None = None,
    *, k: int = 5, baseline: str = "median", pmm_donors: int = 5,
) -> dict:
    """Report potential method eligibility before excluding the actual holdout.

    Invalid targets raise ValueError. Valid targets with fewer than two observed
    values return insufficient_data. Omitted predictors select the baseline alone.
    """
    from .trial import _CANDIDATE_METHODS, _SIMPLE_BASELINES, _validate_pmm_donors

    if not isinstance(data, pd.DataFrame):
        raise ValueError("Supply a pandas DataFrame.")
    if isinstance(k, (bool, np.bool_)) or not isinstance(k, (int, np.integer)) or k < 1:
        raise ValueError("k must be a positive integer.")
    pmm_donors = _validate_pmm_donors(pmm_donors)
    if isinstance(baseline, bool) or not isinstance(baseline, str):
        raise ValueError("baseline must be a string method name.")
    if baseline in _CANDIDATE_METHODS:
        raise ValueError(f"{baseline!r} is a sophisticated candidate and cannot be used as a baseline.")
    if baseline not in _SIMPLE_BASELINES:
        raise ValueError(
            f"Unknown baseline {baseline!r}. Choose one of: {', '.join(sorted(_SIMPLE_BASELINES))}."
        )
    if predictor_cols is None:
        predictor_cols = ()
    if isinstance(predictor_cols, str):
        raise ValueError("Supply predictor names as a sequence, for example ['x'].")
    target = _numeric_column(data, target_col)
    missing = np.isnan(target)
    n_missing = int(missing.sum())
    n_observed = len(data) - n_missing
    predictors = {
        name: _inspect_predictor(data, name, target_col, missing) for name in predictor_cols
    }
    eligible = [name for name, detail in predictors.items() if detail["reason"] is None]
    split_reason = None if n_observed >= 2 else "Need one observed target to train and one to hide."
    regression_reason = split_reason
    if regression_reason is None and not eligible:
        regression_reason = "No usable predictor."
    knn_reason = regression_reason
    if knn_reason is None and n_observed - 1 < k:
        knn_reason = f"KNN needs {k} training rows after holding out at least one target."
    pmm_reason = regression_reason
    if pmm_reason is None and n_observed - 1 < 1:
        pmm_reason = "PMM needs at least one training donor after holding out a target."
    return {
        "status": "insufficient_data" if split_reason else "ready",
        "n_observed": n_observed,
        "n_missing": n_missing,
        "missing_fraction": n_missing / len(data) if len(data) else None,
        "baseline": baseline,
        "pmm_donors": pmm_donors,
        "predictors": predictors,
        "eligible_predictors": eligible,
        "methods": {
            baseline: {"eligible": split_reason is None, "reason": split_reason},
            "linear_regression": {"eligible": regression_reason is None, "reason": regression_reason},
            "knn": {"eligible": knn_reason is None, "reason": knn_reason},
            "pmm": {"eligible": pmm_reason is None, "reason": pmm_reason},
        },
    }
