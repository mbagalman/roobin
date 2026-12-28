import pandas as pd

from roobin import compare


def _segmented_pay():
    """Pay levels differ sharply by segment; experience has only a mild slope."""
    rows = []
    for x in range(6):
        rows.append({"segment": "east", "years": float(x), "pay": 10.0 + 0.5 * x})
    for x in range(6):
        rows.append({"segment": "west", "years": float(x), "pay": 50.0 + 0.5 * x})
    rows.append({"segment": "east", "years": 3.0, "pay": None})
    return pd.DataFrame(rows)


def test_group_baseline_flips_recommendation_and_replays():
    data = _segmented_pay()
    global_baseline = compare(
        data, "pay", ["years"], n_hidden=3, n_trials=12, seed=42, k=2, threshold=2,
        baseline="median",
    )
    group_baseline = compare(
        data, "pay", ["years"], n_hidden=3, n_trials=12, seed=42, k=2, threshold=2,
        baseline="group_median", baseline_group_col="segment",
    )

    assert "consider linear regression" in global_baseline["report"]
    assert "Keep group-wise median imputation for point accuracy" in group_baseline["report"]

    global_gain = global_baseline["summary"]["scenarios"]["uniform_random"]["candidates"][
        "linear_regression"
    ]["median_paired_gain"]
    group_gain = group_baseline["summary"]["scenarios"]["uniform_random"]["candidates"][
        "linear_regression"
    ]["median_paired_gain"]
    assert global_gain > 2
    assert group_gain <= 2

    assert compare(data, **global_baseline["settings"]) == global_baseline
    assert compare(data, **group_baseline["settings"]) == group_baseline
