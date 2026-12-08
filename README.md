# roobin

roobin compares median imputation, linear regression, and k-nearest neighbors (KNN) on observed values you choose to hide.

## Development setup

From the repository root on Windows, create a virtual environment, install the package in editable mode, and run the tests:

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
.\.venv\Scripts\python.exe -m pytest
```

## Try a fixed trial

```python
import pandas as pd
from roobin import run_trial

data = pd.DataFrame({"x": [0, 1, None, 3, 4, 5], "y": [1, 3, 5, 7, 9, None]})
result = run_trial(data, "y", ["x"], hidden_positions=[1, 4], k=2)
print(result["methods"]["knn"])
```

## Repeat the comparison with a seed

```python
from roobin import run_random_trials

report = run_random_trials(data, "y", ["x"], n_hidden=2, n_trials=10, seed=42, k=2)
first = report["trials"][0]
print(first["trial_id"], first["hidden_positions"], first["methods"]["median"]["mae"])
```

Each trial draws a fresh uniform sample of observed row positions and uses it for all three methods. Positions are zero-based offsets in the original row order. Reuse `report["settings"]` with the same data to reproduce the run. If the requested count would leave no training rows, the report returns `insufficient_data`, a reason, and an empty trial list.

## Check suitability before choosing a split

```python
from roobin import assess_suitability

report = assess_suitability(data, "y", predictor_cols=["x"], k=2)
print(report["n_observed"], report["missing_fraction"])
print(report["eligible_predictors"], report["methods"])
```

The report counts observed and missing targets and explains each predictor exclusion. A usable numeric predictor also has a count and fraction available on rows where the target is missing. That fraction is `None` when there are no target gaps. Pass the trial’s `k` to check potential KNN eligibility before choosing a split (default 5). The trial checks eligibility again on the actual training rows.

`run_trial` fills predictor gaps using training medians and standardizes KNN inputs using the filled training rows. The result records the fitted statistics, excluded predictors and reasons, and each method’s holdout coverage. Completed candidates report MAE and paired gain (median MAE minus candidate MAE). The original one-predictor `run_fixed_trial` helper retains its existing output format.

Invalid targets raise `ValueError`. With fewer than two observed target values the report returns `insufficient_data`, since a holdout needs both a training row and a scoring row. With enough observations and no usable predictor, `run_fixed_trial(data, "y", None, hidden_positions=[1])` still scores the median and explains why regression was skipped.

## Try the original validator

```python
import pandas as pd
from roobin import validate_input

data = pd.DataFrame({"score": [*range(120), None]})
report = validate_input(data, "score")
print(report["overall_status"], report["summary_message"])
```

## Project files

- [Product specification](docs/product-specification.md) defines the first release.
- [Development roadmap](ROADMAP.md) describes the milestones and acceptance checks.
- [Package source](src/roobin/) and [tests](tests/) contain the working prototype.
- [Archive](Archive/) holds the two historical planning PDFs from June 2025.
