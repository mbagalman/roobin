import pandas as pd
import numpy as np  # Whoops! Forgot the lifeblood of data science.
from typing import List
from .validation_checks import (
    check_data_types,
    check_constant_values,
    check_sample_size,
    check_missingness_threshold,
    check_skewness,
    detect_mar_pattern
)

# Generate imputation recommendations based on the results of each check.
# Think of it as a snarky guidance counselor: blunt, but helpful.
def _generate_recommendations(checks):
    recommendations = []

    dtype_check = checks.get("data_type", {})
    if dtype_check.get("status") == "warning":
        if "convertible" in dtype_check.get("message", ""):
            recommendations.append("Convert column to numeric using pd.to_numeric() before imputation.")
        else:
            recommendations.append("Column type issue detected; verify data format.")

    sample_check = checks.get("sample_size", {})
    if sample_check.get("status") == "warning":
        sample_count = sample_check.get("value", 0)
        if sample_count < 50:
            recommendations.append("Very low sample size; consider data collection or use simple mean/median imputation.")
        else:
            recommendations.append("Low sample size; avoid complex methods like MICE or Random Forest.")

    constant_check = checks.get("constant_values", {})
    if constant_check.get("status") == "warning":
        unique_count = constant_check.get("unique_values", 0)
        if unique_count == 1:
            recommendations.append("Column has constant values; imputation is not meaningful.")
        elif unique_count == 2:
            recommendations.append("Column has only 2 unique values; consider if imputation is appropriate.")
        else:
            recommendations.append("Column has very low variance; imputation results may be unreliable.")

    skew_check = checks.get("skewness", {})
    if skew_check.get("status") == "warning":
        skew_value = skew_check.get("skewness", 0)
        if abs(skew_value) > 3:
            recommendations.append("Highly skewed data; strongly consider log transformation or Box-Cox transformation.")
        elif skew_check.get("outlier_pct", 0) > 0.1:
            recommendations.append("Many outliers detected; consider outlier treatment before imputation.")
        else:
            recommendations.append("Moderate skewness detected; consider transformation for better imputation results.")

    mar_check = checks.get("mar_pattern", {})
    if mar_check.get("mar_likely"):
        auc_score = mar_check.get("auc_score", 0)
        if auc_score > 0.8:
            recommendations.append("Strong MAR pattern detected; use MICE or Random Forest imputation.")
        else:
            recommendations.append("Moderate MAR pattern; consider KNN or regression-based imputation.")

    return recommendations

# The all-seeing eye of input validation.
# Runs all checks, catches obvious mistakes, and delivers one tidy report.
def validate_input(df: pd.DataFrame, target_col: str, feature_cols: List[str] = None, config: dict = None):
    """
    Master validation function to run all input checks and generate a report.

    Examples:
        >>> import numpy as np
        >>> df = pd.DataFrame({'target': [1, 2, np.nan, 4], 'feature': [10, 20, 30, 40]})
        >>> result = validate_input(df, 'target')
        >>> print(result['overall_status'])
        'pass'

        >>> config = {'min_rows': 50, 'max_pct_missing': 0.9}
        >>> result = validate_input(df, 'target', config=config)

        >>> result = validate_input(df, 'target', feature_cols=['feature'])
    """
    try:
        # Step 1: Basic sanity checks — did they even send us data?
        if df is None or df.empty:
            return {
                "overall_status": "fail",
                "summary_message": "Empty or invalid dataframe provided",
                "checks": {},
                "recommendations": ["Provide a valid non-empty dataframe."]
            }

        if not isinstance(target_col, str) or not target_col:
            return {
                "overall_status": "fail",
                "summary_message": "Invalid target column specified",
                "checks": {},
                "recommendations": ["Provide a valid column name as a string."]
            }

        checks = {}

        # Step 2: Validate feature columns if provided
        if feature_cols is not None:
            if not isinstance(feature_cols, list):
                return {
                    "overall_status": "fail",
                    "summary_message": "feature_cols must be a list of column names.",
                    "checks": {},
                    "recommendations": ["Pass a list of column names for feature_cols, or leave it None."]
                }

            missing_features = [col for col in feature_cols if col not in df.columns]
            if missing_features:
                return {
                    "overall_status": "fail",
                    "summary_message": f"Feature columns not found: {missing_features}",
                    "checks": {"input_validation": {"status": "fail", "message": f"Missing columns: {missing_features}"}},
                    "recommendations": ["Check column names and ensure all specified features exist in the dataframe."]
                }
            if target_col in feature_cols:
                feature_cols = [col for col in feature_cols if col != target_col]  # We're validating it already, thanks.

        # Step 3: Config sanity check — don't let them sneak in garbage keys
        config = config or {}
        valid_keys = {"min_rows", "max_pct_missing", "skew_threshold", "auc_threshold"}
        invalid_keys = set(config.keys()) - valid_keys
        if invalid_keys:
            return {
                "overall_status": "fail",
                "summary_message": f"Invalid config parameters: {invalid_keys}",
                "checks": {},
                "recommendations": [f"Valid config keys are: {valid_keys}"]
            }

        # Step 4: Run checks in order of dependency
        checks["data_type"] = check_data_types(df, target_col)
        dtype_status = checks["data_type"].get("status")

        if dtype_status == "fail":
            # If we can't even trust the column's data type, don't bother checking further
            for skipped_check in ["constant_values", "sample_size", "missingness", "skewness", "mar_pattern"]:
                checks[skipped_check] = {"status": "skipped", "message": "Skipped due to invalid data type."}
        else:
            # All other checks require a valid data type
            checks["constant_values"] = check_constant_values(df, target_col)
            checks["sample_size"] = check_sample_size(df, target_col, min_rows=config.get("min_rows", 100))
            checks["missingness"] = check_missingness_threshold(df, target_col, max_pct_missing=config.get("max_pct_missing", 0.8))
            checks["skewness"] = check_skewness(df, target_col, skew_threshold=config.get("skew_threshold", 2.0))

            # Feature-based MAR pattern check
            if feature_cols is not None and len(feature_cols) > 0:
                predictors_df = df[feature_cols + [target_col]]
            else:
                predictors_df = df

            checks["mar_pattern"] = detect_mar_pattern(predictors_df, target_col, auc_threshold=config.get("auc_threshold", 0.75))

        # Step 5: Aggregate results — how bad is it?
        statuses = [check["status"] for check in checks.values() if check["status"] != "skipped"]
        warning_count = statuses.count("warning")
        fail_count = statuses.count("fail")

        if fail_count > 0:
            overall_status = "fail"
            summary_message = f"Validation failed ({fail_count} critical issues)"
        elif warning_count > 2:
            overall_status = "warning"
            summary_message = f"Validation passed with significant concerns ({warning_count} warnings)"
        elif warning_count > 0:
            overall_status = "warning"
            summary_message = f"Validation passed with minor warnings ({warning_count} warnings)"
        else:
            overall_status = "pass"
            summary_message = "Validation passed successfully"

        # Step 6: Give the people what they want: advice
        recommendations = _generate_recommendations(checks)

        # Step 7: Provide summary stats — because context is everything
        summary_stats = {}
        if checks["data_type"]["status"] != "fail":
            target_data = df[target_col].dropna()
            if len(target_data) > 0:
                try:
                    summary_stats = {
                        "mean": float(target_data.mean()),
                        "std": float(target_data.std()),
                        "min": float(target_data.min()),
                        "max": float(target_data.max()),
                        "n_total": len(df),
                        "n_missing": int(df[target_col].isna().sum()),
                        "pct_missing": float(df[target_col].isna().mean())
                    }
                except (ValueError, TypeError) as e:
                    summary_stats = {"error": f"Could not calculate stats: {str(e)}"}

        # Final delivery: one dictionary to rule them all
        return {
            "overall_status": overall_status,
            "summary_message": summary_message,
            "checks": checks,
            "recommendations": recommendations,
            "summary_stats": summary_stats
        }

    except Exception as e:
        # If even our validator breaks, we admit defeat (but with grace).
        return {
            "overall_status": "fail",
            "summary_message": f"Validation failed with error: {str(e)}",
            "checks": {},
            "recommendations": ["Check input data format and try again."]
        }
