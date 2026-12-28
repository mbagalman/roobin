import numpy as np
import pandas as pd
import pytest

from roobin import apply_imputation, compare, run_trial


def test_group_median_matches_hand_checked_training_stats():
    data = pd.DataFrame({
        "g": ["a", "a", "b", "b", "b"],
        "x": range(5),
        "y": [10.0, 20.0, 100.0, 200.0, 300.0],
    })
    result = run_trial(
        data, "y", ["x"], [1, 3], k=1, baseline="group_median", baseline_group_col="g",
    )
    assert result["baseline"] == "group_median"
    assert result["baseline_group_col"] == "g"
    assert result["n_group_fallback"] == 0
    # Training rows: a→10, b→{100,300}. Holdouts: a→20, b→200.
    assert result["methods"]["group_median"]["predictions"] == [10.0, 200.0]
    assert result["methods"]["group_median"]["mae"] == 5.0
    assert result["methods"]["linear_regression"]["paired_gain"] == pytest.approx(
        5.0 - result["methods"]["linear_regression"]["mae"]
    )


def test_group_mean_and_missing_group_label_form_their_own_group():
    data = pd.DataFrame({
        "g": ["a", None, "a", None],
        "y": [2.0, 10.0, 4.0, 20.0],
    })
    result = run_trial(
        data, "y", [], [1, 2], k=1, baseline="group_mean", baseline_group_col="g",
    )
    # Training: a→2, missing-label→20. Holdouts: missing-label→10, a→4.
    assert result["methods"]["group_mean"]["predictions"] == pytest.approx([20.0, 2.0])


def test_empty_training_group_falls_back_to_global_statistic():
    data = pd.DataFrame({
        "g": ["a", "b", "b", "b"],
        "y": [10.0, 100.0, 200.0, 300.0],
    })
    result = run_trial(
        data, "y", [], [0], k=1, baseline="group_median", baseline_group_col="g",
    )
    # Only group a is hidden; training is all b → global median 200.
    assert result["n_group_fallback"] == 1
    assert result["methods"]["group_median"]["predictions"] == [200.0]
    assert result["methods"]["group_median"]["n_group_fallback"] == 1

    applied = apply_imputation(
        pd.DataFrame({"g": ["a", "b", "b"], "y": [np.nan, 100.0, 300.0]}),
        "y", "group_median", baseline_group_col="g",
    )
    assert applied["n_group_fallback"] == 1
    assert applied["data"].loc[0, "y"] == 200.0


def test_compare_group_baseline_replays_and_reports_roles():
    data = pd.DataFrame({
        "y": [4.0, 5.0, 7.0, 9.0, 0.0, 1.0, 8.0, 9.0],
        "x": range(8),
        "segment": ["east"] * 4 + ["west"] * 4,
        "work": ["self"] * 2 + ["employee"] * 6,
    })
    result = compare(
        data, "y", ["x"], n_hidden=2, n_trials=4, seed=42, k=2,
        baseline="group_median", baseline_group_col="segment",
        group_col="work", group_value="self", n_group_hidden=1, threshold=10,
    )
    assert result["settings"]["baseline"] == "group_median"
    assert result["settings"]["baseline_group_col"] == "segment"
    assert "group-wise median imputation within 'segment'" in result["report"]
    assert "Group-stress masking uses 'work'; baseline grouping uses 'segment'" in result["report"]
    assert compare(data, **result["settings"]) == result


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"baseline": "group_median"}, "requires baseline_group_col"),
        ({"baseline": "group_median", "baseline_group_col": "y"}, "differ from the target"),
        ({"baseline": "group_median", "baseline_group_col": "missing"}, "existing column"),
        ({"baseline": "median", "baseline_group_col": "g"}, "only used for group_median"),
        ({"baseline": "linear_regression", "baseline_group_col": "g"}, "sophisticated candidate"),
    ],
)
def test_invalid_group_baseline_configuration(kwargs, match):
    data = pd.DataFrame({"g": ["a", "b", "a"], "y": [1.0, 2.0, 3.0]})
    with pytest.raises(ValueError, match=match):
        run_trial(data, "y", [], [1], k=1, **kwargs)
