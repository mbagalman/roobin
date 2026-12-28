"""Apply a chosen imputation method to one target column."""

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KNeighborsRegressor

from .suitability import _numeric_column, assess_suitability
from .trial import (
    _CANDIDATE_METHODS,
    _GROUP_BASELINES,
    _SIMPLE_BASELINES,
    _baseline_fill,
    _build_predictor_matrices,
    _group_baseline_predictions,
    _group_codes,
    _pmm_predict,
    _validate_baseline_args,
    _validate_baseline_group_col,
    _validate_pmm_donors,
)

_UNSET = object()


def _validate_apply_method(method, constant):
    if isinstance(method, bool) or not isinstance(method, str):
        raise ValueError("method must be a string method name.")
    if method in _SIMPLE_BASELINES:
        return _validate_baseline_args(method, constant)
    if method in _CANDIDATE_METHODS:
        if constant is not None:
            raise ValueError("constant is only used when method='constant'.")
        return method, None
    allowed = ", ".join(sorted(_SIMPLE_BASELINES | _CANDIDATE_METHODS))
    raise ValueError(f"Unknown method {method!r}. Choose one of: {allowed}.")


def _resolve_apply_args(
    target_col, method, predictor_cols, k, constant, baseline_group_col,
    pmm_donors, seed, settings,
):
    """Fill apply arguments from compare() settings when provided."""
    if settings is not None and not isinstance(settings, Mapping):
        raise ValueError("settings must be a mapping, such as result['settings'] from compare().")
    if method is None:
        raise ValueError("Specify which method to apply.")
    if settings is not None:
        if target_col is None:
            target_col = settings["target_col"]
        if predictor_cols is None and "predictor_cols" in settings:
            predictor_cols = settings["predictor_cols"]
        if k is None:
            k = int(settings["k"])
        if constant is _UNSET:
            constant = settings.get("constant") if method == "constant" else None
        if baseline_group_col is None and method in _GROUP_BASELINES:
            baseline_group_col = settings.get("baseline_group_col")
        if pmm_donors is None and "pmm_donors" in settings:
            pmm_donors = settings["pmm_donors"]
        if seed is None and "seed" in settings:
            seed = settings["seed"]
    else:
        if target_col is None:
            raise ValueError("Specify target_col or settings from compare().")
        if k is None:
            k = 5
        if constant is _UNSET:
            constant = None
    if target_col is None:
        raise ValueError("Specify target_col or settings from compare().")
    if pmm_donors is None:
        pmm_donors = 5
    if seed is None:
        seed = 0
    return target_col, method, predictor_cols, int(k), constant, baseline_group_col, pmm_donors, int(seed)


def _fill_positions(column, positions, predictions):
    """Keep observed values exact even when predictions are fractional."""
    dtype = float
    if pd.api.types.is_integer_dtype(column.dtype):
        # Compare Python integers so NumPy cannot round the bounds check.
        observed = column.dropna()
        if len(observed) and (int(observed.min()) < -(2**53) or int(observed.max()) > 2**53):
            dtype = object
    elif isinstance(column.dtype, np.dtype) and column.dtype.kind == "f":
        dtype = np.result_type(column.dtype, float)
    values = column.to_numpy(dtype=dtype, na_value=np.nan, copy=True)
    values[positions] = predictions
    return values


def apply_imputation(
    data: pd.DataFrame,
    target_col: str | None = None,
    method: str | None = None,
    predictor_cols: Sequence[str] | None = None,
    *,
    k: int | None = None,
    constant=_UNSET,
    baseline_group_col: str | None = None,
    pmm_donors: int | None = None,
    seed: int | None = None,
    settings: Mapping | None = None,
) -> dict:
    """Fill missing values in one numeric target using a chosen method.

    Fits on rows where the target is observed and writes predictions only into
    missing target rows. Returns a copy of the frame plus audit metadata. The
    input frame is not mutated.

    After ``compare``, pass ``settings=result["settings"]`` and the method you
    chose (the comparison baseline or a candidate). Recommendation and
    application stay separate steps.
    """
    target_col, method, predictor_cols, k, constant, baseline_group_col, pmm_donors, seed = (
        _resolve_apply_args(
            target_col, method, predictor_cols, k, constant, baseline_group_col,
            pmm_donors, seed, settings,
        )
    )
    method, constant = _validate_apply_method(method, constant)
    pmm_donors = _validate_pmm_donors(pmm_donors)
    if method in _GROUP_BASELINES:
        baseline_group_col = _validate_baseline_group_col(
            data, target_col, method, baseline_group_col,
        )
    elif baseline_group_col is not None:
        raise ValueError("baseline_group_col is only used for group_median or group_mean.")

    baseline_for_suitability = method if method in _SIMPLE_BASELINES else "median"
    suitability = assess_suitability(
        data, target_col, predictor_cols, k=k, baseline=baseline_for_suitability,
        pmm_donors=pmm_donors,
    )
    target = _numeric_column(data, target_col)
    training = ~np.isnan(target)
    missing_positions = np.flatnonzero(~training)
    filled = data.copy(deep=True)
    n_missing = int(missing_positions.size)

    metadata = {
        "method": method,
        "constant": constant,
        "baseline_group_col": baseline_group_col,
        "k": int(k),
        "pmm_donors": pmm_donors,
        "seed": seed,
        "target_col": target_col,
        "predictor_cols": list(suitability["predictors"]),
        "predictors_used": [],
        "preprocessing": {},
        "excluded_predictors": {},
        "n_filled": 0,
        "n_missing": n_missing,
        "n_observed": int(training.sum()),
        "n_group_fallback": 0,
    }

    if n_missing == 0:
        return {"data": filled, **metadata}

    if method in _SIMPLE_BASELINES:
        if method != "constant" and not training.any():
            raise ValueError("Need at least one observed target value to fit the simple method.")
        if method in _GROUP_BASELINES:
            predictions, global_fill, n_fallback = _group_baseline_predictions(
                method, target, training, missing_positions, _group_codes(data, baseline_group_col),
            )
            filled[target_col] = _fill_positions(data[target_col], missing_positions, predictions)
            metadata["n_filled"] = n_missing
            metadata["n_group_fallback"] = n_fallback
            metadata["fill_value"] = global_fill
            return {"data": filled, **metadata}
        fill = _baseline_fill(method, constant, target[training])
        filled[target_col] = _fill_positions(data[target_col], missing_positions, fill)
        metadata["n_filled"] = n_missing
        metadata["fill_value"] = fill
        return {"data": filled, **metadata}

    if not training.any():
        raise ValueError("Need at least one observed target value to fit the candidate method.")

    excluded, stats, used, x_train, x_missing, scaler = _build_predictor_matrices(
        data, suitability, training, missing_positions,
    )
    metadata["excluded_predictors"] = excluded
    metadata["preprocessing"] = stats
    metadata["predictors_used"] = used
    if x_train is None:
        raise ValueError("No usable training predictors.")
    y_train = target[training]
    if method == "knn" and y_train.size < k:
        raise ValueError(f"KNN needs {k} training rows, found {y_train.size}.")

    try:
        if method == "knn":
            model = KNeighborsRegressor(n_neighbors=int(k))
            model.fit(scaler.transform(x_train), y_train)
            predictions = model.predict(scaler.transform(x_missing))
        elif method == "pmm":
            predictions = _pmm_predict(
                x_train, y_train, x_missing, pmm_donors, np.random.default_rng(seed),
            )
        else:
            model = LinearRegression()
            model.fit(x_train, y_train)
            predictions = model.predict(x_missing)
    except (ValueError, FloatingPointError, np.linalg.LinAlgError) as exc:
        raise ValueError(str(exc)) from exc

    if not np.isfinite(predictions).all():
        raise ValueError("Incomplete finite predictions.")

    filled[target_col] = _fill_positions(data[target_col], missing_positions, predictions)
    metadata["n_filled"] = n_missing
    return {"data": filled, **metadata}
