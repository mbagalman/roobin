# roobin

roobin compares median imputation, linear regression, and k-nearest neighbors (KNN) on observed values you choose to hide.

The [worked notebook](examples/imputation-decisions.ipynb) uses the [public comparison call](#compare-methods-and-read-the-recommendation) for two decisions. In the first, the preferred method changes when gaps are concentrated among self-employed respondents. In the second, all three methods tie.

## Installation

Use Python 3.10 or newer. From the source directory, create and activate a virtual environment.

**Windows PowerShell**

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS or Linux**

```sh
python3 -m venv .venv
source .venv/bin/activate
```

Install roobin from the local source directory with `python -m pip install .`.

## Development setup

For development, install an editable copy with the test dependencies in the active environment:

```sh
python -m pip install -e ".[dev]"
python -m pytest
```

To run both examples interactively:

```sh
python -m pip install jupyterlab
python -m jupyterlab examples/imputation-decisions.ipynb
```

## Compare methods and read the recommendation

```python
import pandas as pd
from roobin import compare

survey = pd.DataFrame({
    "income": [48, 65, 32, 40, 50, 61, 72, None],
    "years": [4, 12, 2, 3, 5, 7, 10, 6],
    "work": ["self", "self", "employee", "employee", "employee", None, "employee", "self"],
})
result = compare(survey, "income", ["years"], n_hidden=3, n_trials=10, seed=42, k=2,
                 threshold=2, group_col="work", group_value="self", n_group_hidden=2)
print(result["report"])
```

Omit the group arguments for uniform masking alone. The threshold is the smallest improvement in MAE you consider worthwhile, in target units. Without one, the report describes gain and variability and leaves that decision to you.

Within each scenario, the report ranks methods by their typical paired gain over the median, separately for MAE and Wasserstein distance. Rankings include methods that covered every trial. Partially evaluated candidates retain their scores and coverage in the summary. Inspect `result["scenarios"]` for individual scores, `result["summary"]` for the paired evidence, and `result["suitability"]` for dataset-level findings. To reproduce the comparison, call `compare(survey, **result["settings"])`.

## Try a fixed trial

For a single explicit holdout, use the lower-level trial API below.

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

## Stress-test a group where gaps seem plausible

```python
import pandas as pd
from roobin import run_group_stress_trials

survey = pd.DataFrame({
    "income": [48, 65, 32, 40, 50, 61, 72, None],
    "years": [4, 12, 2, 3, 5, 7, 10, 6],
    "work": ["self", "self", "employee", "employee", "employee", None, "employee", "self"],
})
comparison = run_group_stress_trials(
    survey, "income", ["years"], group_col="work", group_value="self",
    n_hidden=3, n_group_hidden=2, n_trials=10, seed=42, k=2,
)
print(comparison["group_stress"]["trials"][0]["group_counts"])
```

Both scenarios hide three observed incomes per trial. The stress scenario hides exactly two among the self-employed, who account for two of the seven observed incomes. Employment status defines the scenario independently of the model predictors. Missing group labels count as outside. This tests an assumption about where gaps might occur. If the requested allocation exceeds either side’s capacity or fails to increase the group’s share, the report explains the skipped stress scenario and retains the uniform trials.

## Summarize the paired differences

```python
from roobin import summarize_trials

summary = summarize_trials(comparison, threshold=2)
print(summary["target_missing_fraction"])
for name, scenario in summary["scenarios"].items():
    regression = scenario["candidates"]["linear_regression"]
    print(name, regression["median_paired_gain"], regression["gain_quartiles"],
          regression["fraction_exceeding_threshold"], regression["n_completed_pairs"])
```

Use either a uniform run or the combined stress-test report. A gain of 2 means the candidate reduced MAE by 2 target units on that trial. Ties count in the denominator for the win fraction. Only gains strictly above the optional threshold count toward the fraction exceeding it.

Each scenario includes median Wasserstein distances for individual methods and the median baseline-minus-candidate distance on shared completed trials. Smaller distance means the predictions more closely match the distribution of the hidden values. Check the coverage alongside each score. Unavailable statistics return `None`.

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

## Project files

- [Product specification](docs/product-specification.md) defines the first release.
- [Development roadmap](ROADMAP.md) describes the milestones and acceptance checks.
- [Package source](src/roobin/) and [tests](tests/) implement and verify the comparison workflow.
- [Archive](Archive/) holds the two historical planning PDFs from June 2025.

## License

roobin is available under the [MIT License](LICENSE).
