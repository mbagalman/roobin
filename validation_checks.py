# validation_module.py (utils.py content)

import numpy as np
import pandas as pd
from scipy.stats import skew
from sklearn.linear_model import LogisticRegression
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer


def check_missingness_threshold(df: pd.DataFrame, target_col: str, max_pct_missing: float = 0.8):
    # Check if the target column exists (because users are humans, and humans forget stuff)
    if target_col not in df.columns:
        return {"status": "fail", "message": f"Column '{target_col}' not found"}

    # Calculate percentage of missing values in the target column
    pct_missing = df[target_col].isna().mean()

    # Assign status based on thresholds — we’re not mad, just disappointed
    if pct_missing > max_pct_missing:
        status = "fail"
    elif pct_missing > 0.5:
        status = "warning"
    else:
        status = "pass"

    return {"status": status, "value": pct_missing, "message": f"{pct_missing:.1%} missing"}


def check_sample_size(df: pd.DataFrame, target_col: str, min_rows: int = 100):
    # Did the user remember to include the column? Let's hope so
    if target_col not in df.columns:
        return {"status": "fail", "message": f"Column '{target_col}' not found"}

    # Count non-missing rows (a.k.a. rows that actually help us)
    non_null_count = df[target_col].notna().sum()

    # Give the user some advice depending on how tragically small their sample is
    if non_null_count < 10:
        status = "fail"
        message = f"Only {non_null_count} usable rows - insufficient for any imputation method"
    elif non_null_count < min_rows:
        status = "warning"
        message = f"{non_null_count} usable rows - consider simpler methods (mean/median)"
    else:
        status = "pass"
        message = f"{non_null_count} usable rows (sufficient)"

    return {"status": status, "value": non_null_count, "message": message}


def check_skewness(df: pd.DataFrame, target_col: str, skew_threshold: float = 2.0, outlier_pct_threshold: float = 0.05):
    # Basic existence check for the column (because life is hard and bugs are real)
    if target_col not in df.columns:
        return {"status": "fail", "message": f"Column '{target_col}' not found"}

    x = df[target_col].dropna()
    if x.empty:
        return {"status": "skipped", "message": "Column has no valid data."}

    # Compute skewness, because symmetry is overrated
    sk = skew(x)
    q1, q3 = np.percentile(x, [25, 75])
    iqr = q3 - q1

    # If there's no spread, there’s no point in pretending we can impute
    if iqr == 0:
        return {
            "status": "warning",
            "skewness": float('nan'),
            "outlier_pct": 0.0,
            "message": "Column has constant values - no variation for imputation"
        }

    # Count outliers the old-fashioned way (with a ruler and some sass)
    lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    outlier_pct = ((x < lower) | (x > upper)).mean()

    status = "warning" if sk > skew_threshold or outlier_pct > outlier_pct_threshold else "pass"
    return {
        "status": status,
        "skewness": sk,
        "outlier_pct": outlier_pct,
        "message": f"Skewness: {sk:.2f}, Outliers: {outlier_pct:.1%}"
    }


def detect_mar_pattern(df: pd.DataFrame, target_col: str, auc_threshold: float = 0.6, min_features: int = 2, max_rows: int = 10000):
    # Validate that we're not hallucinating the column
    if target_col not in df.columns:
        return {"status": "fail", "message": f"Column '{target_col}' not found"}

    # If the dataset is huge, let’s not crash your laptop. Downsample responsibly.
    if len(df) > max_rows:
        missing_mask = df[target_col].isna()
        n_missing = int(missing_mask.sum() * max_rows / len(df))
        n_present = max_rows - n_missing
        missing_sample = df[missing_mask].sample(n=min(n_missing, missing_mask.sum()), random_state=42)
        present_sample = df[~missing_mask].sample(n=min(n_present, (~missing_mask).sum()), random_state=42)
        df_sample = pd.concat([missing_sample, present_sample])
    else:
        df_sample = df

    predictors = df_sample.drop(columns=[target_col])
    categorical_cols = predictors.select_dtypes(include=['object', 'category']).columns

    # Warn about features that would make a one-hot encoder cry
    high_cardinality = [col for col in categorical_cols if df_sample[col].nunique() > 50]
    if high_cardinality:
        return {
            "status": "info",
            "message": f"High-cardinality categorical features may affect MAR detection: {high_cardinality}"
        }

    # Drop predictors that are mostly NaN or have no variance — because they're useless
    predictors = predictors.dropna(axis=1, thresh=0.9 * len(df_sample))
    predictors = predictors.loc[:, predictors.nunique() > 1]
    complete = predictors.dropna()

    # If your data's too sparse or feature-poor, we’re skipping MAR
    if complete.shape[1] < min_features or complete.shape[0] < 30:
        return {"status": "skipped", "message": "Not enough complete features/rows for MAR detection."}

    try:
        # Update categorical/numeric column lists to match cleaned data
        categorical_cols_filtered = [col for col in categorical_cols if col in complete.columns]
        numeric_cols_filtered = complete.select_dtypes(include=[np.number]).columns

        # Build the transformer — either with or without our beloved one-hot mess
        if len(categorical_cols_filtered) > 0:
            enc = ColumnTransformer([
                ("cat", OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_cols_filtered),
                ("num", "passthrough", numeric_cols_filtered)
            ])
        else:
            enc = ColumnTransformer([
                ("num", "passthrough", numeric_cols_filtered)
            ])

        # Transform the predictors
        X = enc.fit_transform(complete)

        # Create the binary label for missingness (yes/no question: is it gone?)
        y = df_sample[target_col].isna().loc[complete.index].astype(int)

        # Don't go crazy selecting features — just grab a reasonable slice
        k = min(10, X.shape[1])
        selector = SelectKBest(f_classif, k=k)
        X_new = selector.fit_transform(X, y)

        # Train a logistic regression model because it’s fast, simple, and mostly harmless
        model = LogisticRegression(max_iter=1000)
        model.fit(X_new, y)

        # Predict probabilities and calculate AUC to assess MAR potential
        probs = model.predict_proba(X_new)[:, 1]
        auc = roc_auc_score(y, probs)
        status = "warning" if auc > auc_threshold else "pass"

        return {
            "status": status,
            "auc_score": auc,
            "model_type": "logistic_regression",
            "mar_likely": auc > auc_threshold,
            "message": f"AUC: {auc:.2f}"
        }
    except Exception as e:
        # If we crash, we crash gracefully (no stack traces for the faint of heart)
        return {"status": "skipped", "message": f"MAR detection failed: {str(e)}"}


def check_data_types(df: pd.DataFrame, target_col: str):
    """
    Check if the target column is numeric or convertible to numeric.

    Parameters:
        df (pd.DataFrame): The input dataframe.
        target_col (str): The name of the target column.

    Returns:
        dict: Dictionary with status, dtype, is_convertible, sample size tested, and message.
    """
    try:
        # Let’s not hallucinate columns, shall we?
        if target_col not in df.columns:
            return {"status": "fail", "message": f"Column '{target_col}' not found"}

        col_dtype = df[target_col].dtype
        is_numeric = pd.api.types.is_numeric_dtype(col_dtype)

        if not is_numeric:
            non_null_vals = df[target_col].dropna()
            if len(non_null_vals) == 0:
                return {"status": "skipped", "message": "No non-null values to validate type"}

            sample_size = min(1000, len(non_null_vals))
            sample_vals = non_null_vals.iloc[:sample_size]

            try:
                converted = pd.to_numeric(sample_vals, errors='raise')
                if sample_vals.dtype == 'object':
                    back_converted = converted.astype(str)
                    if not sample_vals.astype(str).equals(back_converted):
                        status = "warning"
                        message = f"Column is {col_dtype} - convertible but may lose precision"
                    else:
                        status = "warning"
                        message = f"Column is {col_dtype} but cleanly convertible to numeric"
                else:
                    status = "warning"
                    message = f"Column is {col_dtype} but appears convertible to numeric"
            except (ValueError, TypeError):
                status = "fail"
                message = f"Column is {col_dtype}, not numeric and not convertible"

            return {
                "status": status,
                "dtype": str(col_dtype),
                "is_convertible": status == "warning",
                "sample_size_tested": sample_size,
                "message": message
            }
        else:
            return {
                "status": "pass",
                "dtype": str(col_dtype),
                "is_convertible": False,
                "sample_size_tested": None,
                "message": f"Column is numeric ({col_dtype})"
            }
    except Exception as e:
        return {"status": "skipped", "message": f"Data type check failed: {str(e)}"}


def check_constant_values(df: pd.DataFrame, target_col: str, threshold: float = 0.95, max_sample: int = 50000):
    """
    Check if the target column has too many identical or nearly identical values.

    Parameters:
        df (pd.DataFrame): The input dataframe.
        target_col (str): The name of the target column.
        threshold (float): Threshold for most common value dominance.
        max_sample (int): Maximum number of rows to use for performance in large datasets.

    Returns:
        dict: Dictionary with status, most_common_pct, unique_values, and message.
    """
    if target_col not in df.columns:
        return {"status": "fail", "message": f"Column '{target_col}' not found"}

    # Sample for performance, because 10 million rows is just rude
    non_null = df[target_col].dropna()
    if len(non_null) > max_sample:
        non_null = non_null.sample(n=max_sample, random_state=42)

    if len(non_null) == 0:
        return {"status": "skipped", "message": "No non-null values"}

    value_counts = non_null.value_counts()
    most_common_pct = value_counts.iloc[0] / len(non_null)
    unique_values = len(value_counts)
    status = "pass"
    message = f"{most_common_pct:.1%} of values are identical (<{threshold:.0%} threshold)"

    is_numeric = pd.api.types.is_numeric_dtype(non_null.dtype)
    is_nearly_constant = False

    # Check for near-constants using CV and fallback range logic
    if is_numeric and len(non_null) > 1:
        std = non_null.std()
        if std == 0:
            is_nearly_constant = True
        else:
            mean = non_null.mean()
            if abs(mean) < 1e-10:
                value_range = non_null.max() - non_null.min()
                if value_range < 1e-6:
                    is_nearly_constant = True
            else:
                cv = std / abs(mean)
                if cv < 0.01:
                    is_nearly_constant = True

    # Check for repeated alternating pattern (e.g., just 1s and 2s endlessly)
    if unique_values == 2 and len(non_null) > 10:
        top_two_pct = value_counts.iloc[:2].sum() / len(non_null)
        if top_two_pct > 0.99:
            return {
                "status": "warning",
                "most_common_pct": most_common_pct,
                "unique_values": unique_values,
                "message": f"Column alternates between only 2 values ({top_two_pct:.1%} coverage)"
            }

    if most_common_pct > threshold or is_nearly_constant:
        status = "warning"
        message = f"{most_common_pct:.1%} of values are identical or nearly constant (>{threshold:.0%} threshold)"

    return {
        "status": status,
        "most_common_pct": most_common_pct,
        "unique_values": unique_values,
        "message": message
    }
