import numpy as np
import pandas as pd
import pytest

from roobin import run_random_trials, run_trial


def test_seed_replays_scores_and_all_methods_share_the_positional_holdout():
    data = pd.DataFrame(
        {"y": [1, None, 5, 9, 2, None, 7, 4, 3], "x": [1, 2, 4, None, 3, 7, 8, 6, 9]},
        index=[7, 4, 7, -1, 2, 20, -2, 11, 10],
    )
    original = data.copy(deep=True)
    result = run_random_trials(data, "y", ["x"], n_hidden=2, n_trials=4, seed=123, k=2)
    assert result["status"] == "completed"
    assert result == run_random_trials(data, **result["settings"])
    masks = [tuple(sorted(trial["hidden_positions"])) for trial in result["trials"]]
    assert len(set(masks)) > 1
    assert [trial["trial_id"] for trial in result["trials"]] == [1, 2, 3, 4]
    for trial in result["trials"]:
        positions = trial["hidden_positions"]
        assert len(set(positions)) == trial["n_hidden"] == 2
        assert trial["n_train"] == 5
        truth = data["y"].iloc[positions].to_numpy()
        assert np.isfinite(truth).all()
        replay = run_trial(data, "y", ["x"], positions, k=2, seed=123)
        assert replay["methods"] == trial["methods"]
        for method in trial["methods"].values():
            if method["status"] != "completed":
                continue
            assert method["mae"] == pytest.approx(np.abs(truth - method["predictions"]).mean())
    pd.testing.assert_frame_equal(data, original)


@pytest.mark.parametrize("values, size", [([None, None], 1), ([1, 2, None], 2), ([1, 2], 3)])
def test_infeasible_mask_returns_reason_without_trials(values, size):
    report = run_random_trials(pd.DataFrame({"y": values}), "y", n_trials=2, n_hidden=size, seed=42)
    assert report["status"] == "insufficient_data"
    assert "retain a training row" in report["reason"]
    assert report["trials"] == []


def test_one_training_row_is_feasible_and_method_skips_are_retained():
    data = pd.DataFrame({"y": [3, None, 8]})
    result = run_random_trials(data, "y", n_hidden=1, n_trials=1, seed=0)
    trial, = result["trials"]
    assert trial["n_train"] == 1
    assert trial["methods"]["median"]["mae"] == 5
    assert trial["methods"]["knn"]["status"] == "skipped"


@pytest.mark.parametrize("name,value", [
    ("seed", -1), ("seed", None), ("n_trials", 0), ("n_hidden", 1.5), ("n_hidden", True),
])
def test_invalid_settings_raise(name, value):
    settings = {"seed": 0, "n_trials": 1, "n_hidden": 1, name: value}
    with pytest.raises(ValueError, match=name):
        run_random_trials(pd.DataFrame({"y": [1, 2]}), "y", **settings)
