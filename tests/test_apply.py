import numpy as np
import pandas as pd
import pytest

from roobin import apply_imputation, compare


@pytest.mark.parametrize("dtype, large", [
    ("Int64", 2**53 + 1), ("Int64", -(2**53 + 1)), ("UInt64", 2**64 - 1),
])
@pytest.mark.parametrize("method", [
    "median", "mean", "constant", "group_mean", "group_median",
    "linear_regression", "knn", "pmm",
])
def test_preserves_large_observed_integers(dtype, large, method):
    data = pd.DataFrame({
        "y": pd.array([large, None, 2, 3], dtype=dtype),
        "x": [0, 1, 2, 3],
        "group": ["a", "b", "b", "b"],
    }, index=[4, 4, 7, 8])
    original = data.copy(deep=True)
    kwargs = {"constant": 0.5} if method == "constant" else {}
    if method.startswith("group_"):
        kwargs["baseline_group_col"] = "group"
    filled = apply_imputation(
        data, "y", method, ["x"], k=1, seed=42, **kwargs,
    )["data"]
    assert int(filled.y.iloc[0]) == large
    assert filled.y.iloc[2:].tolist() == [2, 3]
    assert pd.notna(filled.y.iloc[1])
    if method == "constant":
        assert filled.y.iloc[1] == 0.5
    if method.startswith("group_"):
        assert filled.y.iloc[1] == 2.5
    pd.testing.assert_frame_equal(filled.drop(columns="y"), data.drop(columns="y"))
    pd.testing.assert_frame_equal(data, original)


def test_nullable_integers_allow_fractional_prediction():
    data = pd.DataFrame({"y": pd.array([1, None, 2], dtype="Int64")})
    filled = apply_imputation(data, "y", "median")["data"]
    assert filled.y.tolist() == [1, 1.5, 2]
    assert filled.y.dtype == np.float64


def test_median_fills_only_missing_target_and_preserves_input():
    data = pd.DataFrame({
        "x": [0, 1, 2, 3],
        "y": [1.0, 3.0, 5.0, np.nan],
        "label": ["a", "b", "c", "d"],
    })
    original = data.copy(deep=True)
    result = apply_imputation(data, "y", "median")
    filled = result["data"]
    assert result["method"] == "median"
    assert result["n_filled"] == 1
    assert result["fill_value"] == 3.0
    assert filled.loc[3, "y"] == 3.0
    assert list(filled["y"].iloc[:3]) == [1.0, 3.0, 5.0]
    assert list(filled["label"]) == ["a", "b", "c", "d"]
    assert list(filled["x"]) == [0, 1, 2, 3]
    pd.testing.assert_frame_equal(data, original)
    assert filled is not data


def test_mean_and_constant_simple_fills():
    data = pd.DataFrame({"y": [1.0, 5.0, np.nan, np.nan]})
    mean = apply_imputation(data, "y", "mean")
    assert mean["fill_value"] == 3.0
    assert list(mean["data"]["y"]) == pytest.approx([1.0, 5.0, 3.0, 3.0])

    constant = apply_imputation(data, "y", "constant", constant=0)
    assert constant["constant"] == 0.0
    assert constant["fill_value"] == 0.0
    assert list(constant["data"]["y"]) == pytest.approx([1.0, 5.0, 0.0, 0.0])
    assert list(data["y"].isna()) == [False, False, True, True]


def test_linear_regression_and_knn_fill_missing_targets():
    data = pd.DataFrame({"x": [0.0, 1.0, 2.0, 3.0], "y": [1.0, 3.0, 5.0, np.nan]})
    regression = apply_imputation(data, "y", "linear_regression", ["x"])
    assert regression["n_filled"] == 1
    assert regression["predictors_used"] == ["x"]
    assert regression["data"].loc[3, "y"] == pytest.approx(7.0)

    knn = apply_imputation(data, "y", "knn", ["x"], k=1)
    assert knn["data"].loc[3, "y"] == pytest.approx(5.0)


def test_no_missing_targets_returns_unchanged_copy():
    data = pd.DataFrame({"y": [1.0, 2.0, 3.0]})
    result = apply_imputation(data, "y", "median")
    assert result["n_filled"] == 0
    assert result["n_missing"] == 0
    pd.testing.assert_series_equal(result["data"]["y"], data["y"])


def test_constant_can_fill_when_all_targets_missing():
    data = pd.DataFrame({"y": [np.nan, np.nan]})
    result = apply_imputation(data, "y", "constant", constant=-1)
    assert list(result["data"]["y"]) == [-1.0, -1.0]


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"method": "unknown"}, "Unknown method"),
        ({"method": "constant"}, "requires a numeric constant"),
            ({"method": "median", "constant": 0}, "only used when"),
            ({"method": "linear_regression", "constant": 0}, "only used when method='constant'"),
        ({"method": "linear_regression"}, "No usable training predictors"),
        ({"method": "knn", "predictor_cols": ["x"], "k": 5}, "KNN needs 5 training rows"),
        ({"method": "mean"}, "Need at least one observed target"),
    ],
)
def test_invalid_apply_inputs_raise(kwargs, match):
    if match == "Need at least one observed target":
        data = pd.DataFrame({"y": [np.nan, np.nan]})
    else:
        data = pd.DataFrame({"x": [0.0, 1.0, 2.0], "y": [1.0, 2.0, np.nan]})
    method = kwargs.pop("method")
    with pytest.raises(ValueError, match=match):
        apply_imputation(data, "y", method, **kwargs)


def test_compare_keep_baseline_then_apply_from_settings():
    data = pd.DataFrame({"x": range(6), "y": [0.0, 1.0, 2.0, 3.0, 4.0, np.nan]})
    original = data.copy(deep=True)
    result = compare(data, "y", ["x"], n_hidden=2, n_trials=6, seed=42, threshold=10)
    assert "Keep median imputation for point accuracy" in result["report"]
    applied = apply_imputation(
        data, method=result["settings"]["baseline"], settings=result["settings"],
    )
    assert applied["method"] == "median"
    assert applied["n_filled"] == 1
    assert applied["data"].loc[5, "y"] == pytest.approx(np.median([0, 1, 2, 3, 4]))
    assert list(applied["data"]["y"].iloc[:5]) == [0.0, 1.0, 2.0, 3.0, 4.0]
    pd.testing.assert_frame_equal(data, original)
    again = apply_imputation(
        data, method=result["settings"]["baseline"], settings=result["settings"],
    )
    pd.testing.assert_frame_equal(applied["data"], again["data"])


def test_compare_favor_candidate_then_apply_from_settings():
    data = pd.DataFrame({"x": range(6), "y": [0.0, 1.0, 2.0, 3.0, 4.0, np.nan]})
    original = data.copy(deep=True)
    result = compare(data, "y", ["x"], n_hidden=2, n_trials=6, seed=42, threshold=0.25)
    assert "consider linear regression" in result["report"]
    applied = apply_imputation(data, method="linear_regression", settings=result["settings"])
    assert applied["method"] == "linear_regression"
    assert applied["data"].loc[5, "y"] == pytest.approx(5.0)
    direct = apply_imputation(data, "y", "linear_regression", ["x"], k=result["settings"]["k"])
    pd.testing.assert_frame_equal(applied["data"], direct["data"])
    pd.testing.assert_frame_equal(data, original)


def test_constant_baseline_settings_supply_fill_value_only_for_constant_method():
    data = pd.DataFrame({"x": range(4), "y": [1.0, 3.0, 5.0, np.nan]})
    result = compare(
        data, "y", ["x"], n_hidden=1, n_trials=3, seed=0, k=1,
        baseline="constant", constant=0, threshold=100,
    )
    baseline_fill = apply_imputation(
        data, method=result["settings"]["baseline"], settings=result["settings"],
    )
    assert baseline_fill["method"] == "constant"
    assert baseline_fill["data"].loc[3, "y"] == 0.0
    candidate = apply_imputation(data, method="linear_regression", settings=result["settings"])
    assert candidate["constant"] is None
    assert candidate["data"].loc[3, "y"] == pytest.approx(7.0)
