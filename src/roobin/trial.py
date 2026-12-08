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


def run_trial(
    data: pd.DataFrame,
    target_col: str,
    predictor_cols: Sequence[str] | None,
    hidden_positions: Sequence[int],
    *,
    k: int = 5,
) -> dict:
    """Compare median, linear regression and KNN on one positional holdout.

    Each method reports coverage against the same ordered hidden positions.
    A completed candidate's paired gain is baseline MAE minus its own MAE.
    Preprocessing statistics are keyed by predictor, in model input order.
    """
    suitability = assess_suitability(data, target_col, predictor_cols, k=k)
    target = _numeric_column(data, target_col)
    return _run_assessed_trial(data, target, suitability, hidden_positions, k)


def _run_assessed_trial(data, target, suitability, hidden_positions, k):
    positions, training, truth = _split(target, hidden_positions)
    y_train = target[training]
    baseline = _score(np.full(truth.shape, np.median(y_train)), truth)
    methods = {"median": baseline}
    excluded = {}
    stats = {}
    train_columns = []
    test_columns = []
    for name, detail in suitability["predictors"].items():
        if detail["reason"]:
            excluded[name] = detail["reason"]
            continue
        values = _numeric_column(data, name)
        train = values[training]
        observed = train[~np.isnan(train)]
        if not observed.size:
            excluded[name] = "All training values are missing."
            continue
        if observed.min() == observed.max():
            excluded[name] = "Constant on training rows."
            continue
        median = float(np.median(observed))
        test = values[positions]
        train_columns.append(np.where(np.isnan(train), median, train))
        test_columns.append(np.where(np.isnan(test), median, test))
        stats[name] = {"median": median}

    if train_columns:
        x_train = np.column_stack(train_columns)
        x_test = np.column_stack(test_columns)
        scaler = StandardScaler().fit(x_train)
        for name, mean, scale in zip(stats, scaler.mean_, scaler.scale_):
            stats[name].update(mean=float(mean), scale=float(scale))

    for name, model in (("linear_regression", LinearRegression()), ("knn", KNeighborsRegressor(n_neighbors=int(k)))):
        if not train_columns:
            methods[name] = _skipped("No usable training predictors.", truth.size)
            continue
        if name == "knn" and y_train.size < k:
            methods[name] = _skipped(f"KNN needs {k} training rows, found {y_train.size}.", truth.size)
            continue
        try:
            if name == "knn":
                model.fit(scaler.transform(x_train), y_train)
                predictions = model.predict(scaler.transform(x_test))
            else:
                model.fit(x_train, y_train)
                predictions = model.predict(x_test)
        except (ValueError, FloatingPointError, np.linalg.LinAlgError) as exc:
            methods[name] = _skipped(str(exc), truth.size)
            continue
        score = _score(predictions, truth)
        if score["status"] == "completed":
            score["paired_gain"] = baseline["mae"] - score["mae"]
        methods[name] = score

    return {
        "hidden_positions": positions.tolist(),
        "k": int(k),
        "preprocessing": stats,
        "excluded_predictors": excluded,
        "methods": methods,
    }
