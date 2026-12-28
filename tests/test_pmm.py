import numpy as np
import pandas as pd
import pytest

from roobin import apply_imputation, run_trial


def test_pmm_with_one_donor_matches_closest_training_target():
    data = pd.DataFrame({"x": [0.0, 1.0, 2.0, 3.0], "y": [0.0, 2.0, 4.0, 6.0]})
    result = run_trial(data, "y", ["x"], [3], k=1, pmm_donors=1, seed=0)
    pmm = result["methods"]["pmm"]
    assert pmm["status"] == "completed"
    # Predictive means follow y=2x; closest training mean to 6 is 4 (y=4).
    assert pmm["predictions"] == [4.0]
    assert pmm["predictions"][0] in {0.0, 2.0, 4.0}


def test_pmm_predictions_are_training_donor_values_and_seed_replays():
    data = pd.DataFrame({"x": range(6), "y": [1.0, 3.0, 5.0, 7.0, 9.0, 11.0]})
    first = run_trial(data, "y", ["x"], [1, 4], k=2, pmm_donors=3, seed=7)
    second = run_trial(data, "y", ["x"], [1, 4], k=2, pmm_donors=3, seed=7)
    assert first["methods"]["pmm"] == second["methods"]["pmm"]
    training_values = {1.0, 5.0, 7.0, 11.0}  # observed targets not hidden
    for value in first["methods"]["pmm"]["predictions"]:
        assert value in training_values
    other = run_trial(data, "y", ["x"], [1, 4], k=2, pmm_donors=3, seed=99)
    # With a multi-donor pool, a different seed can change the draw.
    assert other["methods"]["pmm"]["status"] == "completed"


def test_pmm_skips_without_predictors_and_rejects_as_baseline():
    data = pd.DataFrame({"y": [1.0, 2.0, 3.0, 4.0]})
    methods = run_trial(data, "y", [], [2], k=1, pmm_donors=2, seed=0)["methods"]
    assert methods["pmm"]["status"] == "skipped"
    assert "predictors" in methods["pmm"]["reason"].lower() or "No usable" in methods["pmm"]["reason"]
    with pytest.raises(ValueError, match="sophisticated candidate"):
        run_trial(data, "y", [], [2], baseline="pmm")


def test_pmm_apply_uses_donor_values():
    data = pd.DataFrame({"x": [0.0, 1.0, 2.0, 3.0], "y": [0.0, 2.0, 4.0, np.nan]})
    result = apply_imputation(data, "y", "pmm", ["x"], pmm_donors=1, seed=0)
    assert result["n_filled"] == 1
    assert result["data"].loc[3, "y"] in {0.0, 2.0, 4.0}
    assert result["data"].loc[3, "y"] == pytest.approx(4.0)


@pytest.mark.parametrize("pmm_donors", [0, -1, True, 1.5])
def test_invalid_pmm_donors_raise(pmm_donors):
    with pytest.raises(ValueError, match="pmm_donors"):
        run_trial(pd.DataFrame({"x": range(3), "y": range(3)}), "y", ["x"], [1], pmm_donors=pmm_donors)
