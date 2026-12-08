import pandas as pd
import pytest

from roobin import run_group_stress_trials, run_trial, summarize_trials


def _report(gains, baseline_distances, candidate_distances):
    trials = []
    for gain, baseline_distance, candidate_distance in zip(gains, baseline_distances, candidate_distances):
        baseline = {"status": "completed", "mae": 5, "wasserstein_distance": baseline_distance}
        candidate = {"status": "skipped"} if gain is None else {
            "status": "completed", "mae": 5 - gain, "wasserstein_distance": candidate_distance,
        }
        trials.append({"methods": {"median": baseline, "linear_regression": candidate,
                                   "knn": {"status": "skipped"}}})
    return {"status": "completed", "scenario": "uniform_random", "trials": trials,
            "suitability": {"missing_fraction": 0.125}}


def test_paired_mae_example_with_tie_threshold_and_skip():
    report = _report([-1, 0, 1, 4, None], [1] * 5, [0] * 5)
    summary = summarize_trials(report, threshold=1)
    assert summary["target_missing_fraction"] == 0.125
    scenario = summary["scenarios"]["uniform_random"]
    reg = scenario["candidates"]["linear_regression"]
    assert (reg["n_completed_pairs"], reg["n_attempted"]) == (4, 5)
    assert reg["median_paired_gain"] == 0.5
    assert reg["gain_quartiles"] == (-0.25, 1.75)
    assert reg["win_fraction"] == 0.5
    assert reg["fraction_exceeding_threshold"] == 0.25
    knn = scenario["candidates"]["knn"]
    assert knn["n_completed_pairs"] == 0 and knn["win_fraction"] is None
    assert knn["gain_quartiles"] is None and knn["fraction_exceeding_threshold"] is None


def test_distribution_gains_are_paired_before_aggregation():
    report = _report([0, 1, 2], [1, 4, 10], [0, 3, 2])
    scenario = summarize_trials(report)["scenarios"]["uniform_random"]
    assert scenario["methods"]["median"]["median_wasserstein_distance"] == 4
    assert scenario["methods"]["linear_regression"]["median_wasserstein_distance"] == 2
    reg = scenario["candidates"]["linear_regression"]
    assert reg["median_paired_wasserstein_gain"] == 1
    assert reg["n_wasserstein_pairs"] == 3 and reg["fraction_exceeding_threshold"] is None


def test_pre_r06_scores_keep_mae_coverage_without_distribution_scores():
    report = _report([1], [4], [3])
    del report["trials"][0]["methods"]["linear_regression"]["wasserstein_distance"]
    scenario = summarize_trials(report)["scenarios"]["uniform_random"]
    reg = scenario["candidates"]["linear_regression"]
    assert reg["median_paired_gain"] == 1
    assert reg["n_wasserstein_pairs"] == 0 and reg["median_paired_wasserstein_gain"] is None
    assert scenario["methods"]["linear_regression"]["median_wasserstein_distance"] is None


@pytest.mark.parametrize("shift", [0, 3])
def test_trial_scores_distribution_on_held_out_rows(shift):
    data = pd.DataFrame({"y": [4, 4, 4 + shift, 4 + shift]})
    score = run_trial(data, "y", [], [2, 3])["methods"]["median"]
    assert score["wasserstein_distance"] == shift


@pytest.mark.parametrize("group", ["self", "unknown"])
def test_group_report_keeps_scenarios_separate_including_skips(group):
    data = pd.DataFrame({"y": [1, 8, 3, 4, 5, None], "group": ["self"] * 2 + ["other"] * 4})
    report = run_group_stress_trials(data, "y", group_col="group", group_value=group,
                                     n_group_hidden=2, n_hidden=2, n_trials=2, seed=4)
    summary = summarize_trials(report)
    assert summary["target_missing_fraction"] == 1 / 6
    uniform = summary["scenarios"]["uniform_random"]
    assert uniform == summarize_trials(report["uniform_random"])["scenarios"]["uniform_random"]
    stress = summary["scenarios"]["group_stress"]
    if group == "unknown":
        assert stress["status"] == "skipped" and stress["reason"]
        assert stress["methods"]["median"]["n_attempted"] == 0
        assert stress["methods"]["median"]["median_wasserstein_distance"] is None
    else:
        assert stress["methods"]["median"]["n_completed"] == 2
        assert stress["methods"]["median"]["median_wasserstein_distance"] == 3.5


@pytest.mark.parametrize("value", [True, -1, float("nan"), float("inf"), "2"])
def test_invalid_threshold(value):
    with pytest.raises(ValueError, match="threshold"):
        summarize_trials({}, threshold=value)
