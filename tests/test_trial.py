import numpy as np
import pandas as pd
import pytest

from roobin import run_fixed_trial


def test_fixed_trial_matches_hand_calculation_and_preserves_input():
    data = pd.DataFrame({"x": range(6), "y": [1, 3, 5, 7, 9, np.nan]}, index=range(10, 16))
    original = data.copy(deep=True)
    result = run_fixed_trial(data, "y", "x", [1, 4])
    assert result["hidden_positions"] == [1, 4]
    assert result["median"] == {"predictions": [5, 5], "mae": 3}
    assert result["linear_regression"]["predictions"] == pytest.approx([3, 9])
    assert result["linear_regression"]["mae"] == pytest.approx(0)
    assert result["paired_gain"] == pytest.approx(3)
    pd.testing.assert_frame_equal(data, original)


def test_changed_holdout_answers_affect_scores_but_not_predictions():
    data = pd.DataFrame({"x": range(6), "y": [1, 50, 5, 7, -50, np.nan]})
    result = run_fixed_trial(data, "y", "x", [4, 1])
    assert result["median"]["predictions"] == [5, 5]
    assert result["linear_regression"]["predictions"] == pytest.approx([9, 3])
    assert result["paired_gain"] == pytest.approx(-3)


@pytest.mark.parametrize("positions", [[], [-1], [4], [1, 1], [0.5], [True], [3], [0, 1, 2]])
def test_rejects_invalid_split(positions):
    data = pd.DataFrame({"x": range(4), "y": [1, 3, 5, np.nan]})
    with pytest.raises(ValueError):
        run_fixed_trial(data, "y", "x", positions)


@pytest.mark.parametrize("positions", [[True, 2], [2, np.bool_(False)]])
def test_mixed_boolean_and_integer_positions_are_rejected(positions):
    data = pd.DataFrame({"x": range(4), "y": [1, 3, 5, 7]})
    with pytest.raises(ValueError, match="Boolean"):
        run_fixed_trial(data, "y", "x", positions)
