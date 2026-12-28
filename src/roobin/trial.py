"""Compare imputers on a single, explicitly chosen holdout."""

from collections.abc import Sequence

import numpy as np
import pandas as pd
from scipy.stats import wasserstein_distance
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import StandardScaler

from .suitability import _numeric_column, assess_suitability


def _split(target, hidden_positions):
    positions = np.asarray(hidden_positions)
    if positions.ndim != 1 or not positions.size or positions.dtype.kind not in "iu":
        raise ValueError("Supply a nonempty sequence of integer row positions.")
    # Mixed sequences can promote booleans to integer offsets during conversion.
    if any(isinstance(position, (bool, np.bool_)) for position in hidden_positions):
        raise ValueError("Boolean values cannot be used as row positions.")
    if np.any(positions < 0) or np.any(positions >= len(target)):
        raise ValueError("Hidden positions must be within the data.")
    if np.unique(positions).size != positions.size:
        raise ValueError("Hidden positions must be unique.")
    truth = target[positions]
    if np.isnan(truth).any():
        raise ValueError("Only observed targets can be hidden.")

    training = ~np.isnan(target)
    training[positions] = False
    if not training.any():
        raise ValueError("At least one observed target must remain for training.")
    return positions, training, truth


def run_fixed_trial(
    data: pd.DataFrame,
    target_col: str,
    predictor_col: str | None,
    hidden_positions: Sequence[int],
) -> dict:
    """Compare the median and regression using one complete predictor.

    Positions are zero-based row offsets. Predictions follow the supplied order.
    Pass None for a median-only trial. Positive gain favors regression.
    """
    if predictor_col == target_col:
        raise ValueError("Choose a predictor distinct from the target.")
    suitability = assess_suitability(data, target_col, [] if predictor_col is None else [predictor_col])
    target = _numeric_column(data, target_col)
    positions, training, truth = _split(target, hidden_positions)

    baseline = np.full(truth.shape, np.median(target[training]))
    baseline_mae = float(mean_absolute_error(truth, baseline))
    result = {
        "hidden_positions": positions.tolist(),
        "median": {"predictions": baseline.tolist(), "mae": baseline_mae},
    }
    if not suitability["eligible_predictors"]:
        reason = suitability["methods"]["linear_regression"]["reason"]
        if predictor_col is not None:
            reason = suitability["predictors"][predictor_col]["reason"]
        return {**result, "linear_regression": {"status": "skipped", "reason": reason}, "paired_gain": None}
    features = _numeric_column(data, predictor_col).reshape(-1, 1)
    if np.isnan(features[~np.isnan(target)]).any():
        reason = "Missing predictor values on observed-target rows require preprocessing."
        return {**result, "linear_regression": {"status": "skipped", "reason": reason}, "paired_gain": None}
    model = LinearRegression().fit(features[training], target[training])
    regression = model.predict(features[positions])
    regression_mae = float(mean_absolute_error(truth, regression))
    result["linear_regression"] = {"predictions": regression.tolist(), "mae": regression_mae}
    result["paired_gain"] = baseline_mae - regression_mae
    return result


_SIMPLE_BASELINES = frozenset({"median", "mean", "constant", "group_median", "group_mean"})
_GROUP_BASELINES = frozenset({"group_median", "group_mean"})
_CANDIDATE_METHODS = frozenset({"linear_regression", "knn", "pmm"})
_CANDIDATE_ORDER = ("linear_regression", "knn", "pmm")


def _skipped(reason, total, predicted=0):
    return {"status": "skipped", "reason": reason, "n_predicted": predicted, "n_hidden": total}


def _score(predictions, truth):
    count = int(np.isfinite(predictions).sum())
    if count != truth.size:
        return _skipped("Incomplete finite predictions.", truth.size, count)
    return {
        "status": "completed",
        "n_predicted": count,
        "n_hidden": truth.size,
        "predictions": predictions.tolist(),
        "mae": float(mean_absolute_error(truth, predictions)),
        "wasserstein_distance": float(wasserstein_distance(truth, predictions)),
    }


def _validate_baseline_args(baseline, constant):
    """Reject invalid baseline/constant combinations before fitting."""
    if isinstance(baseline, bool) or not isinstance(baseline, str):
        raise ValueError("baseline must be a string method name.")
    if baseline in _CANDIDATE_METHODS:
        raise ValueError(f"{baseline!r} is a sophisticated candidate and cannot be used as a baseline.")
    if baseline not in _SIMPLE_BASELINES:
        raise ValueError(
            f"Unknown baseline {baseline!r}. Choose one of: {', '.join(sorted(_SIMPLE_BASELINES))}."
        )
    if baseline == "constant":
        if constant is None:
            raise ValueError("baseline='constant' requires a numeric constant value.")
        if isinstance(constant, (bool, np.bool_)) or not isinstance(
            constant, (int, float, np.integer, np.floating)
        ):
            raise ValueError("constant must be a finite numeric fill value.")
        if not np.isfinite(float(constant)):
            raise ValueError("constant must be a finite numeric fill value.")
        return baseline, float(constant)
    if constant is not None:
        raise ValueError("constant is only used when baseline='constant'.")
    return baseline, None


def _validate_baseline_group_col(data, target_col, baseline, baseline_group_col):
    """Require a grouping column only for group-wise simple baselines."""
    if baseline in _GROUP_BASELINES:
        if baseline_group_col is None:
            raise ValueError(f"baseline={baseline!r} requires baseline_group_col.")
        if baseline_group_col == target_col:
            raise ValueError("baseline_group_col must differ from the target.")
        if baseline_group_col not in data.columns or not isinstance(data[baseline_group_col], pd.Series):
            raise ValueError("baseline_group_col must identify a single existing column.")
        return baseline_group_col
    if baseline_group_col is not None:
        raise ValueError("baseline_group_col is only used for group_median or group_mean.")
    return None


def _group_codes(data, baseline_group_col):
    """Integer group codes; missing labels share sentinel code -1."""
    codes, _uniques = pd.factorize(data[baseline_group_col], use_na_sentinel=True)
    return np.asarray(codes)


def _baseline_fill(baseline, constant, y_train):
    """Return the simple fill value used for every holdout prediction."""
    baseline, constant = _validate_baseline_args(baseline, constant)
    if baseline in _GROUP_BASELINES:
        raise ValueError("Group baselines require per-row predictions.")
    if baseline == "constant":
        return constant
    if baseline == "median":
        return float(np.median(y_train))
    return float(np.mean(y_train))


def _group_baseline_predictions(baseline, target, training, positions, group_codes):
    """Predict with within-group training stats; fall back to the global training stat.

    Missing group labels are one group (factorize sentinel). Rows whose group has
    no training observations receive the global training median or mean.
    """
    reducer = np.median if baseline == "group_median" else np.mean
    y_train = target[training]
    train_codes = group_codes[training]
    grouped = {}
    for code, value in zip(train_codes.tolist(), y_train.tolist()):
        grouped.setdefault(code, []).append(value)
    group_fills = {code: float(reducer(values)) for code, values in grouped.items()}
    global_fill = float(reducer(y_train))
    predictions = []
    n_fallback = 0
    for code in group_codes[positions].tolist():
        if code in group_fills:
            predictions.append(group_fills[code])
        else:
            predictions.append(global_fill)
            n_fallback += 1
    return np.asarray(predictions, dtype=float), global_fill, n_fallback


def _validate_pmm_donors(pmm_donors):
    if isinstance(pmm_donors, bool) or not isinstance(pmm_donors, (int, np.integer)) or pmm_donors < 1:
        raise ValueError("pmm_donors must be a positive integer.")
    return int(pmm_donors)


def _pmm_predict(x_train, y_train, x_test, pmm_donors, rng):
    """Match each test predictive mean to a random nearby training donor's y.

    Fit linear regression on training rows. For each test predictive mean, take
    the ``pmm_donors`` closest training predictive means (ties broken by lower
    training index) and draw one donor uniformly. Predictions are observed
    training target values, never the regression mean itself.
    """
    model = LinearRegression().fit(x_train, y_train)
    yhat_train = model.predict(x_train)
    yhat_test = model.predict(x_test)
    if not np.isfinite(yhat_train).all() or not np.isfinite(yhat_test).all():
        raise ValueError("Non-finite predictive means.")
    n_train = int(y_train.size)
    pool = min(int(pmm_donors), n_train)
    if pool < 1:
        raise ValueError("No training donors available.")
    predictions = np.empty(len(yhat_test), dtype=float)
    train_index = np.arange(n_train)
    for i, pred in enumerate(yhat_test):
        distances = np.abs(yhat_train - pred)
        order = np.lexsort((train_index, distances))
        donors = order[:pool]
        chosen = int(rng.choice(donors))
        predictions[i] = float(y_train[chosen])
    return predictions


def run_trial(
    data: pd.DataFrame,
    target_col: str,
    predictor_cols: Sequence[str] | None,
    hidden_positions: Sequence[int],
    *,
    k: int = 5,
    baseline: str = "median",
    constant: float | None = None,
    baseline_group_col: str | None = None,
    pmm_donors: int = 5,
    seed: int = 0,
) -> dict:
    """Compare a simple baseline with regression, KNN, and PMM on one holdout.

    Baselines are median (default), mean, constant, group_median, or group_mean.
    Group baselines need baseline_group_col. Candidates are scored with paired
    gain = baseline MAE minus candidate MAE on the same hidden positions.
    PMM draws donors with ``seed``; ``pmm_donors`` is the donor pool size.
    """
    suitability = assess_suitability(
        data, target_col, predictor_cols, k=k, baseline=baseline, pmm_donors=pmm_donors,
    )
    target = _numeric_column(data, target_col)
    return _run_assessed_trial(
        data, target, suitability, hidden_positions, k,
        baseline=baseline, constant=constant, baseline_group_col=baseline_group_col,
        target_col=target_col, pmm_donors=pmm_donors, seed=seed,
    )


def _build_predictor_matrices(data, suitability, training_mask, predict_positions):
    """Impute training medians into predictors and standardize for KNN."""
    excluded = {}
    stats = {}
    train_columns = []
    predict_columns = []
    used = []
    for name, detail in suitability["predictors"].items():
        if detail["reason"]:
            excluded[name] = detail["reason"]
            continue
        values = _numeric_column(data, name)
        train = values[training_mask]
        observed = train[~np.isnan(train)]
        if not observed.size:
            excluded[name] = "All training values are missing."
            continue
        if observed.min() == observed.max():
            excluded[name] = "Constant on training rows."
            continue
        median = float(np.median(observed))
        predict = values[predict_positions]
        train_columns.append(np.where(np.isnan(train), median, train))
        predict_columns.append(np.where(np.isnan(predict), median, predict))
        stats[name] = {"median": median}
        used.append(name)

    if not train_columns:
        return excluded, stats, used, None, None, None
    x_train = np.column_stack(train_columns)
    x_predict = np.column_stack(predict_columns)
    scaler = StandardScaler().fit(x_train)
    for name, mean, scale in zip(stats, scaler.mean_, scaler.scale_):
        stats[name].update(mean=float(mean), scale=float(scale))
    return excluded, stats, used, x_train, x_predict, scaler


def _run_assessed_trial(
    data, target, suitability, hidden_positions, k, baseline="median", constant=None,
    baseline_group_col=None, target_col=None, pmm_donors=5, seed=0,
):
    positions, training, truth = _split(target, hidden_positions)
    y_train = target[training]
    baseline, constant = _validate_baseline_args(baseline, constant)
    pmm_donors = _validate_pmm_donors(pmm_donors)
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or seed < 0:
        raise ValueError("seed must be an integer of at least 0.")
    seed = int(seed)
    if target_col is None:
        raise ValueError("target_col is required.")
    baseline_group_col = _validate_baseline_group_col(
        data, target_col, baseline, baseline_group_col,
    )

    n_group_fallback = 0
    if baseline in _GROUP_BASELINES:
        predictions, _global_fill, n_group_fallback = _group_baseline_predictions(
            baseline, target, training, positions, _group_codes(data, baseline_group_col),
        )
        baseline_score = _score(predictions, truth)
    else:
        fill = _baseline_fill(baseline, constant, y_train)
        baseline_score = _score(np.full(truth.shape, fill), truth)
    methods = {baseline: baseline_score}
    if n_group_fallback:
        methods[baseline] = {**baseline_score, "n_group_fallback": n_group_fallback}
    excluded, stats, _used, x_train, x_test, scaler = _build_predictor_matrices(
        data, suitability, training, positions,
    )

    for name in _CANDIDATE_ORDER:
        if x_train is None:
            methods[name] = _skipped("No usable training predictors.", truth.size)
            continue
        if name == "knn" and y_train.size < k:
            methods[name] = _skipped(f"KNN needs {k} training rows, found {y_train.size}.", truth.size)
            continue
        try:
            if name == "knn":
                model = KNeighborsRegressor(n_neighbors=int(k))
                model.fit(scaler.transform(x_train), y_train)
                predictions = model.predict(scaler.transform(x_test))
            elif name == "pmm":
                rng = np.random.default_rng(seed)
                predictions = _pmm_predict(x_train, y_train, x_test, pmm_donors, rng)
            else:
                model = LinearRegression()
                model.fit(x_train, y_train)
                predictions = model.predict(x_test)
        except (ValueError, FloatingPointError, np.linalg.LinAlgError) as exc:
            methods[name] = _skipped(str(exc), truth.size)
            continue
        score = _score(predictions, truth)
        if score["status"] == "completed":
            score["paired_gain"] = baseline_score["mae"] - score["mae"]
        methods[name] = score

    return {
        "hidden_positions": positions.tolist(),
        "baseline": baseline,
        "constant": float(constant) if baseline == "constant" else None,
        "baseline_group_col": baseline_group_col,
        "n_group_fallback": n_group_fallback,
        "k": int(k),
        "pmm_donors": pmm_donors,
        "seed": seed,
        "preprocessing": stats,
        "excluded_predictors": excluded,
        "methods": methods,
    }
