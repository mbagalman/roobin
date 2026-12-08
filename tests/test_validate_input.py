import numpy as np
import pandas as pd

from roobin import validate_input


def test_valid_numeric_data_passes():
    rng = np.random.default_rng(42)
    data = pd.DataFrame({
        "target": np.append(rng.normal(10, 2, 950), [np.nan] * 50),
        "feature1": rng.choice([1, 2, 3], 1000),
        "feature2": rng.normal(5, 1, 1000),
    })
    report = validate_input(data, "target", feature_cols=["feature1", "feature2"])
    assert report["overall_status"] == "pass"
    assert report["summary_stats"]["n_missing"] == 50


def test_nearly_constant_values_warn():
    data = pd.DataFrame({"target": [3.0] * 980 + [4.0] * 20})
    report = validate_input(data, "target")
    assert report["overall_status"] == "warning"
    assert report["checks"]["constant_values"]["status"] == "warning"


def test_mixed_text_target_fails():
    data = pd.DataFrame({"target": ["1", "two", "3", "4.0"] * 250})
    report = validate_input(data, "target")
    assert report["checks"]["data_type"]["status"] == "fail"
    assert report["overall_status"] == "fail"


def test_unknown_feature_fails():
    data = pd.DataFrame({"target": range(100)})
    report = validate_input(data, "target", feature_cols=["nonexistent"])
    assert report["overall_status"] == "fail"
    assert "nonexistent" in report["summary_message"]


def test_empty_dataframe_fails():
    report = validate_input(pd.DataFrame(), "target")
    assert report["overall_status"] == "fail"
    assert "empty" in report["summary_message"].lower()
