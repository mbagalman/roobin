import numpy as np
import pandas as pd
import pytest

from roobin import run_trial
from sklearn.linear_model import LinearRegression


def test_partial_regression_predictions_report_coverage_without_scoring(monkeypatch):
    data = pd.DataFrame({"x": range(6), "y": range(6)})
    monkeypatch.setattr(LinearRegression, "predict", lambda self, x: np.array([1.0, np.nan]))
    methods = run_trial(data, "y", ["x"], [1, 4], k=2)["methods"]
    regression = methods["linear_regression"]
    assert regression["status"] == "skipped" and regression["reason"]
    assert (regression["n_predicted"], regression["n_hidden"]) == (1, 2)
    assert "mae" not in regression and "paired_gain" not in regression
    assert methods["knn"]["status"] == methods["median"]["status"] == "completed"


def test_training_statistics_ignore_held_out_and_originally_missing_targets():
    data = pd.DataFrame({
        "x": [0, np.nan, 2, np.nan, 1000, -999],
        "y": [0, 1, 2, 3, 4, np.nan],
    }, index=[5, 4, 3, 2, 1, 0])
    original = data.copy(deep=True)
    result = run_trial(data, "y", ["x"], [4, 3], k=1)
    pd.testing.assert_frame_equal(data, original)
    assert result["hidden_positions"] == [4, 3]
    assert result["preprocessing"]["x"] == pytest.approx({
        "median": 1, "mean": 1, "scale": np.std([0, 1, 2])
    })
    changed = data.copy()
    changed.iloc[4, 0] = -1e8
    assert run_trial(changed, "y", ["x"], [4, 3], k=1)["preprocessing"] == result["preprocessing"]
    methods = result["methods"]
    assert methods["median"]["predictions"] == [1, 1]
    assert methods["linear_regression"]["predictions"] == pytest.approx([1000, 1])
    assert methods["knn"]["predictions"] == [2, 1]
    for method in methods.values():
        assert method["status"] == "completed"
        assert method["n_predicted"] == method["n_hidden"] == 2
    for name in ["knn", "linear_regression"]:
        assert methods[name]["paired_gain"] == pytest.approx(methods["median"]["mae"] - methods[name]["mae"])


def test_knn_uses_scaled_features_to_choose_neighbor():
    data = pd.DataFrame({"a": [0, 1000, 2000, 100], "b": [0, 2, 0, 2], "y": [1, 8, 3, 5]})
    result = run_trial(data, "y", ["a", "b"], [3], k=1)
    assert result["methods"]["knn"]["predictions"] == [8]


def test_knn_runs_at_default_k_and_skips_one_row_below():
    data = pd.DataFrame({"x": range(6), "y": range(6)})
    exact = run_trial(data, "y", ["x"], [5])
    assert exact["k"] == 5
    assert exact["methods"]["knn"]["predictions"] == [2]
    short = run_trial(data, "y", ["x"], [4, 5])["methods"]
    assert short["knn"] == {
        "status": "skipped", "reason": "KNN needs 5 training rows, found 4.",
        "n_predicted": 0, "n_hidden": 2,
    }
    assert short["linear_regression"]["status"] == short["median"]["status"] == "completed"


def test_training_only_degeneracy_preserves_other_methods_and_baseline():
    data = pd.DataFrame({
        "empty": [np.nan, np.nan, 3, 4], "constant": [1, 1, 2, 2],
        "ok": [1, 2, 3, 4], "y": [1, 2, 3, 4],
    })
    bad = ["empty", "constant"]
    result = run_trial(data, "y", bad, [2, 3], k=1)
    assert result["excluded_predictors"] == {
        "empty": "All training values are missing.", "constant": "Constant on training rows.",
    }
    assert result["methods"]["median"]["predictions"] == [1.5, 1.5]
    for name in ["knn", "linear_regression"]:
        skipped = result["methods"][name]
        assert skipped["status"] == "skipped" and skipped["reason"]
        assert skipped["n_predicted"] == 0 and "paired_gain" not in skipped
    mixed = run_trial(data, "y", [*bad, "ok"], [2, 3], k=1)
    assert mixed["excluded_predictors"] == result["excluded_predictors"]
    assert all(method["status"] == "completed" for method in mixed["methods"].values())


@pytest.mark.parametrize("k", [0, -1, True, 2.5])
def test_invalid_neighbor_counts_raise(k):
    with pytest.raises(ValueError, match="positive integer"):
        run_trial(pd.DataFrame({"y": range(3)}), "y", [], [1], k=k)
