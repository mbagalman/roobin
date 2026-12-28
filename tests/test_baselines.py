import numpy as np
import pandas as pd
import pytest

from roobin import run_trial


def _r01_frame():
    return pd.DataFrame({"x": range(6), "y": [1, 3, 5, 7, 9, np.nan]})


def test_median_baseline_matches_r01_hand_calculation():
    result = run_trial(_r01_frame(), "y", ["x"], [1, 4], k=2)
    assert result["baseline"] == "median"
    assert result["constant"] is None
    assert set(result["methods"]) == {"median", "linear_regression", "knn", "pmm"}
    assert result["methods"]["median"]["predictions"] == [5, 5]
    assert result["methods"]["median"]["mae"] == 3
    assert result["methods"]["linear_regression"]["predictions"] == pytest.approx([3, 9])
    assert result["methods"]["linear_regression"]["mae"] == pytest.approx(0)
    assert result["methods"]["linear_regression"]["paired_gain"] == pytest.approx(3)


def test_mean_baseline_uses_training_mean_and_paired_gains():
    result = run_trial(_r01_frame(), "y", ["x"], [1, 4], k=2, baseline="mean")
    assert result["baseline"] == "mean"
    assert result["constant"] is None
    assert "median" not in result["methods"]
    mean_fill = (1 + 5 + 7) / 3
    assert result["methods"]["mean"]["predictions"] == pytest.approx([mean_fill, mean_fill])
    expected_mae = (abs(3 - mean_fill) + abs(9 - mean_fill)) / 2
    assert result["methods"]["mean"]["mae"] == pytest.approx(expected_mae)
    regression = result["methods"]["linear_regression"]
    assert regression["predictions"] == pytest.approx([3, 9])
    assert regression["paired_gain"] == pytest.approx(expected_mae - regression["mae"])
    assert result["methods"]["knn"]["paired_gain"] == pytest.approx(
        expected_mae - result["methods"]["knn"]["mae"]
    )


def test_constant_baseline_fills_every_holdout_row():
    result = run_trial(_r01_frame(), "y", ["x"], [1, 4], k=2, baseline="constant", constant=0)
    assert result["baseline"] == "constant"
    assert result["constant"] == 0.0
    assert result["methods"]["constant"]["predictions"] == [0.0, 0.0]
    assert result["methods"]["constant"]["mae"] == 6
    assert result["methods"]["linear_regression"]["paired_gain"] == pytest.approx(6)


@pytest.mark.parametrize("baseline", ["linear_regression", "knn"])
def test_rejects_sophisticated_methods_as_baseline(baseline):
    with pytest.raises(ValueError, match="sophisticated candidate"):
        run_trial(_r01_frame(), "y", ["x"], [1, 4], k=2, baseline=baseline)


def test_constant_baseline_requires_numeric_value():
    with pytest.raises(ValueError, match="requires a numeric constant"):
        run_trial(_r01_frame(), "y", ["x"], [1, 4], k=2, baseline="constant")


@pytest.mark.parametrize("constant", [True, "0", np.nan, np.inf])
def test_rejects_invalid_constant_values(constant):
    with pytest.raises(ValueError, match="constant"):
        run_trial(_r01_frame(), "y", ["x"], [1, 4], k=2, baseline="constant", constant=constant)


def test_constant_argument_only_allowed_for_constant_baseline():
    with pytest.raises(ValueError, match="only used when baseline='constant'"):
        run_trial(_r01_frame(), "y", ["x"], [1, 4], k=2, baseline="median", constant=0)


def test_unknown_baseline_is_rejected():
    with pytest.raises(ValueError, match="Unknown baseline"):
        run_trial(_r01_frame(), "y", ["x"], [1, 4], k=2, baseline="mode")
