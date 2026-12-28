import pandas as pd
import pytest

from roobin import compare


def test_stable_but_small_gain_recommends_median_and_can_be_replayed():
    data = pd.DataFrame({"y": range(6), "x": range(6)})
    result = compare(data, "y", ["x"], n_trials=6, n_hidden=2, seed=42, threshold=10)
    assert compare(data, **result["settings"]) == result
    summary = result["summary"]["scenarios"]["uniform_random"]
    regression = summary["candidates"]["linear_regression"]
    assert 0 < regression["median_paired_gain"] < 10
    assert regression["win_fraction"] == 1
    assert regression["fraction_exceeding_threshold"] == 0
    assert "Keep median imputation for point accuracy" in result["report"]
    assert "KNN needs 5 training rows, found 4" in result["report"]
    assert result["suitability"]["methods"]["knn"]["eligible"]
    assert summary["methods"]["knn"]["n_completed"] == 0


def test_masking_reversal_and_distribution_tradeoff_match_rankings():
    data = pd.DataFrame({
        "y": [4, 5, 7, 9, 0, 1, 8, 9, 2, 3, 8, 4], "x": range(12),
        "group": [True] * 4 + [False] * 8,
    })
    result = compare(data, "y", ["x"], n_hidden=3, n_trials=5, seed=42, k=2,
                     group_col="group", group_value=True, n_group_hidden=3)
    uniform, stress = result["rankings"]["uniform_random"], result["rankings"]["group_stress"]
    assert uniform["MAE"][0] == ["pmm"] and uniform["Wasserstein"][0] == ["knn"]
    assert stress["MAE"][0] == stress["Wasserstein"][0] == ["linear_regression"]
    assert "MAE ranking changed under group masking" in result["report"]
    assert "leading methods differ" in result["report"]
    assert "judge whether the added complexity is worthwhile" in result["report"]
    assert result["settings"]["threshold"] is None
    assert result["settings"]["pmm_donors"] == 5


def test_no_completed_pairs_and_skipped_stress_scenario():
    data = pd.DataFrame({"y": [1, 2, 3, 4], "group": ["a"] * 4})
    result = compare(data, "y", n_hidden=2, n_trials=2, seed=42,
                     group_col="group", group_value="absent", n_group_hidden=2)
    assert "Insufficient comparable evidence" in result["report"]
    assert result["scenarios"]["group_stress"]["reason"] in result["report"]
    assert result["rankings"] == {"uniform_random": {}, "group_stress": {}}


def test_infeasible_uniform_holdout_explains_reason():
    result = compare(pd.DataFrame({"y": [1, None]}), "y", n_hidden=1, n_trials=2, seed=42)
    assert result["scenarios"]["uniform_random"]["reason"] in result["report"]
    assert result["rankings"]["uniform_random"] == {}


@pytest.mark.parametrize("target,expected", [
    ([1.0] * 7 + [None], "7 observed and 1 missing (12.5% missing)"),
    ([], "0 observed and 0 missing (no rows to estimate a rate)"),
])
def test_report_opens_with_actual_target_missingness(target, expected):
    data = pd.DataFrame({"y": pd.Series(target, dtype="Float64")})
    result = compare(data, "y", n_hidden=1, n_trials=1, seed=0)
    assert expected in result["report"].splitlines()[0]


def test_threshold_exceeded_recommends_leading_method():
    data = pd.DataFrame({"x": range(6), "y": range(6)})
    result = compare(data, "y", ["x"], n_hidden=2, n_trials=6, seed=42, threshold=0.25)
    assert "For point accuracy, consider linear regression" in result["report"]


def test_group_settings_require_group_column():
    with pytest.raises(ValueError, match="group_col"):
        compare(pd.DataFrame({"y": range(6)}), "y", n_hidden=1, n_trials=1, seed=0, group_value="a")


def test_median_baseline_matches_default_and_replays_from_settings():
    data = pd.DataFrame({"y": range(6), "x": range(6)})
    default = compare(data, "y", ["x"], n_hidden=2, n_trials=6, seed=42, threshold=10)
    explicit = compare(
        data, "y", ["x"], n_hidden=2, n_trials=6, seed=42, threshold=10, baseline="median",
    )
    assert explicit == default
    assert default["settings"]["baseline"] == "median"
    assert default["settings"]["constant"] is None
    assert compare(data, **default["settings"]) == default


def test_mean_baseline_changes_gains_and_report_language():
    data = pd.DataFrame({"y": range(6), "x": range(6)})
    median = compare(data, "y", ["x"], n_hidden=2, n_trials=6, seed=42, threshold=10)
    mean = compare(
        data, "y", ["x"], n_hidden=2, n_trials=6, seed=42, threshold=10, baseline="mean",
    )
    assert mean["settings"]["baseline"] == "mean"
    assert mean["summary"]["baseline"] == "mean"
    assert "mean imputation" in mean["report"]
    assert "Keep mean imputation for point accuracy" in mean["report"]
    median_gain = median["summary"]["scenarios"]["uniform_random"]["candidates"]["linear_regression"][
        "median_paired_gain"
    ]
    mean_gain = mean["summary"]["scenarios"]["uniform_random"]["candidates"]["linear_regression"][
        "median_paired_gain"
    ]
    assert mean_gain != median_gain
    assert "mean" in mean["summary"]["scenarios"]["uniform_random"]["methods"]
    assert "median" not in mean["summary"]["scenarios"]["uniform_random"]["methods"]
    assert compare(data, **mean["settings"]) == mean


def test_constant_baseline_replays_and_names_the_simple_approach():
    data = pd.DataFrame({"y": range(6), "x": range(6)})
    result = compare(
        data, "y", ["x"], n_hidden=2, n_trials=4, seed=7, k=2,
        baseline="constant", constant=0, threshold=100,
    )
    assert result["settings"]["baseline"] == "constant"
    assert result["settings"]["constant"] == 0.0
    assert "constant fill" in result["report"]
    assert "Keep constant fill for point accuracy" in result["report"]
    assert compare(data, **result["settings"]) == result
