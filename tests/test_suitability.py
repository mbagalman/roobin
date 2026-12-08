import numpy as np
import pandas as pd
import pytest

from roobin import assess_suitability, run_fixed_trial


def test_reports_coverage_where_target_is_missing_and_keeps_valid_predictor():
    data = pd.DataFrame({
        "y": pd.array([1, 3, 5, None, None], dtype="Int64"),
        "x": pd.array([0, 1, 2, None, 4], dtype="Int64"),
        "bad": [0, 1, 2, np.inf, 4],
    })
    info = assess_suitability(data, "y", ["bad", "x"])
    assert (info["n_observed"], info["n_missing"], info["missing_fraction"]) == (3, 2, 0.4)
    assert info["eligible_predictors"] == ["x"]
    assert "infinity" in info["predictors"]["bad"]["reason"]
    assert info["predictors"]["x"]["available_on_missing_target"] == 1
    assert info["predictors"]["x"]["fraction_available_on_missing_target"] == 0.5
    result = run_fixed_trial(data, "y", info["eligible_predictors"][0], [1])
    assert result["linear_regression"]["predictions"] == pytest.approx([3])


def test_complete_target_can_be_masked():
    data = pd.DataFrame({"x": range(4), "y": range(4)})
    info = assess_suitability(data, "y", ["x"])
    assert info["status"] == "ready"
    assert info["missing_fraction"] == 0
    assert info["predictors"]["x"]["fraction_available_on_missing_target"] is None
    assert run_fixed_trial(data, "y", "x", [2])["linear_regression"]["mae"] == pytest.approx(0)


@pytest.mark.parametrize("target", [[None, None], [np.nan, np.nan], [2.0, np.nan], []])
def test_insufficient_evidence_is_reported(target):
    info = assess_suitability(pd.DataFrame({"y": target}), "y")
    assert info["status"] == "insufficient_data"
    assert info["n_observed"] == sum(pd.notna(target))
    assert all(not method["eligible"] and method["reason"] for method in info["methods"].values())


@pytest.mark.parametrize("values, reason", [
    (["1", "2", "3"], "real numeric"),
    ([True, False, True], "real numeric"),
    ([1, np.inf, 3], "infinity"),
    ([1, -np.inf, 3], "infinity"),
])
def test_invalid_target_errors_and_invalid_predictor_keeps_median(values, reason):
    data = pd.DataFrame({"bad": values, "y": [2, 4, 6]})
    with pytest.raises(ValueError, match=reason):
        assess_suitability(data, "bad")
    info = assess_suitability(data, "y", ["bad"])
    assert info["eligible_predictors"] == []
    assert reason in info["predictors"]["bad"]["reason"]
    result = run_fixed_trial(data, "y", "bad", [2])
    assert result["median"] == {"predictions": [3], "mae": 3}
    assert reason in result["linear_regression"]["reason"]
    assert result["paired_gain"] is None


def test_absent_or_unusable_predictors_have_explicit_reasons():
    data = pd.DataFrame({"y": range(3), "constant": [2] * 3, "empty": [None] * 3})
    info = assess_suitability(data, "y", ["constant", "empty", "unknown", "y"])
    assert info["eligible_predictors"] == []
    for predictor in ("constant", "empty", "unknown", "y"):
        assert info["predictors"][predictor]["reason"]
    info = assess_suitability(data, "y")
    assert info["methods"]["median"]["eligible"]
    assert not info["methods"]["linear_regression"]["eligible"]
    assert run_fixed_trial(data, "y", None, [1])["median"]["predictions"] == [1]
