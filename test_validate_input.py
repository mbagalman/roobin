import pandas as pd
import numpy as np
from validate_input import validate_input

def test_validate_input():
    print("Running tests...")

    # ✅ Test 1: Good data
    df_good = pd.DataFrame({
        "target": np.append(np.random.normal(10, 2, 950), [np.nan] * 50),
        "feature1": np.random.choice([1, 2, 3], 1000),
        "feature2": np.random.normal(5, 1, 1000)
    })
    result1 = validate_input(df_good, "target", feature_cols=["feature1", "feature2"])
    print("\nTest 1 - Good data")
    print("Status:", result1["overall_status"])
    print("Summary:", result1["summary_message"])

    # ⚠️ Test 2: Nearly constant values
    df_const = pd.DataFrame({
        "target": [3.0] * 980 + [4.0] * 20,
        "feature1": np.random.randint(0, 10, 1000)
    })
    result2 = validate_input(df_const, "target", feature_cols=["feature1"])
    print("\nTest 2 - Nearly constant values")
    print("Status:", result2["overall_status"])
    print("Recommendations:", result2["recommendations"])

    # ❌ Test 3: Bad data types
    df_bad_dtype = pd.DataFrame({
        "target": ["1", "two", "3", "4.0"] * 250,
        "feature1": np.random.normal(0, 1, 1000)
    })
    result3 = validate_input(df_bad_dtype, "target", feature_cols=["feature1"])
    print("\nTest 3 - Bad data types")
    print("Status:", result3["overall_status"])
    print("Summary:", result3["summary_message"])

    # 🚫 Test 4: Missing feature column
    df_missing_feature = pd.DataFrame({
        "target": np.random.normal(0, 1, 100),
        "feature1": np.random.normal(0, 1, 100)
    })
    result4 = validate_input(df_missing_feature, "target", feature_cols=["nonexistent"])
    print("\nTest 4 - Missing feature")
    print("Status:", result4["overall_status"])
    print("Summary:", result4["summary_message"])

    # 🔥 Test 5: Empty DataFrame
    df_empty = pd.DataFrame()
    result5 = validate_input(df_empty, "target")
    print("\nTest 5 - Empty DataFrame")
    print("Status:", result5["overall_status"])
    print("Summary:", result5["summary_message"])

    print("\nAll tests complete.")

if __name__ == "__main__":
    test_validate_input()
