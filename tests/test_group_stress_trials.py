import pandas as pd
import pytest

from roobin import run_group_stress_trials, run_random_trials, run_trial


@pytest.mark.parametrize("data,n_hidden,message", [
    (None, 2, "DataFrame"),
    (pd.DataFrame({"y": [1], "group": ["a"]}), None, "n_hidden"),
    (pd.DataFrame({"y": [1], "group": ["a"]}), "3", "n_hidden"),
])
def test_invalid_data_or_holdout_size_raises_value_error(data, n_hidden, message):
    with pytest.raises(ValueError, match=message):
        run_group_stress_trials(data, "y", group_col="group", group_value="a",
                                n_hidden=n_hidden, n_group_hidden=1, n_trials=1, seed=0)


def test_stress_enriches_group_with_matched_replayable_holdouts():
    data = pd.DataFrame({
        "y": [1, 5, 3, 8, 4, 6, 9, 2, 7, None, None],
        "x": range(11),
        "work": pd.Categorical(["self"] * 3 + ["other"] * 5 + [None, "self", "other"]),
    }, index=[7, 7, 2, 11, 4, 0, 0, 3, 8, 1, 2])
    settings = dict(target_col="y", predictor_cols=["x"], n_hidden=4, n_trials=5, seed=44)
    result = run_group_stress_trials(data, **settings, group_col="work",
                                     group_value="self", n_group_hidden=3)
    assert result == run_group_stress_trials(data, **result["settings"])
    uniform = result["uniform_random"]["trials"]
    plain = run_random_trials(data, **settings)["trials"]
    stress = result["group_stress"]
    assert stress["status"] == "completed"
    assert stress["available"] == {"inside": 3, "outside": 6}
    assert stress["requested"] == {"inside": 3, "outside": 1}
    assert len(uniform) == len(stress["trials"]) == 5
    assert sum(t["group_counts"]["inside"] for t in uniform) < 15
    for baseline, enriched, original in zip(uniform, stress["trials"], plain):
        assert baseline["trial_id"] == enriched["trial_id"]
        assert baseline["hidden_positions"] == original["hidden_positions"]
        assert baseline["methods"] == original["methods"]
        assert baseline["n_hidden"] == enriched["n_hidden"] == 4
        positions = enriched["hidden_positions"]
        assert len(set(positions)) == 4 and max(positions) < 9
        assert set(positions) >= {0, 1, 2}
        assert enriched["group_counts"] == {"inside": 3, "outside": 1}
        assert enriched["methods"] == run_trial(data, "y", ["x"], positions, seed=44)["methods"]


@pytest.mark.parametrize("groups, count, reason", [
    (["a", "b", "b", None, "b"], 2, "Inside the group"),
    (["a", "a", "a", "a", None], 1, "Outside the group"),
    (["a", "a", "a", "b", None], 1, "does not exceed"),
])
def test_skipped_stress_retains_uniform_trials(groups, count, reason):
    data = pd.DataFrame({"y": range(5), "group": pd.array(groups, dtype="string")})
    result = run_group_stress_trials(data, "y", group_col="group", group_value="a",
                                     n_group_hidden=count, n_hidden=3, n_trials=2, seed=2)
    stress = result["group_stress"]
    assert stress["status"] == "skipped" and reason in stress["reason"]
    assert stress["trials"] == []
    assert len(result["uniform_random"]["trials"]) == 2


def test_missing_group_value_can_supply_the_complement():
    data = pd.DataFrame({"y": [1, 2, 3, 4, None], "group": pd.array([True, True, pd.NA, False, True], dtype="boolean")})
    result = run_group_stress_trials(data, "y", group_col="group", group_value=True,
                                     n_hidden=3, n_group_hidden=2, n_trials=12, seed=11)
    trials = result["group_stress"]["trials"]
    assert any(2 in t["hidden_positions"] for t in trials)
    assert all(t["group_counts"]["outside"] == 1 for t in trials)
