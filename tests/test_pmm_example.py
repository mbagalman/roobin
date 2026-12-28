import pandas as pd

from roobin import compare


def _spread_sensitive_frame():
    return pd.DataFrame({
        "outcome": [4, 5, 7, 9, 0, 1, 8, 9, 2, 3, 8, 4],
        "x": range(12),
    })


def test_pmm_changes_decision_between_mae_and_wasserstein_and_replays():
    data = _spread_sensitive_frame()
    result = compare(
        data, "outcome", ["x"], n_hidden=3, n_trials=5, seed=42, k=2, threshold=0.5,
    )
    rankings = result["rankings"]["uniform_random"]
    assert rankings["MAE"][0] == ["pmm"]
    assert rankings["Wasserstein"][0] == ["knn"]
    assert "leading methods differ" in result["report"]
    assert "consider predictive mean matching" in result["report"]
    # A distribution-focused reading would instead prefer KNN from the Wasserstein ranking.
    assert "By Wasserstein, the order from highest typical gain is KNN" in result["report"]
    assert compare(data, **result["settings"]) == result
