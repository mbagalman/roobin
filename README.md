# roobin

roobin helps you decide, for **one numeric column**, whether a sophisticated imputation method is worth the effort over a **simple baseline**.

- **Baselines (simple):** `median` (default), `mean`, `constant`, `group_median`, `group_mean`
- **Candidates (sophisticated):** `linear_regression`, `knn`, `pmm` (predictive mean matching)

It hides observed values on purpose, scores every method on the same holdouts, reports paired gains in your target’s units (plus Wasserstein distance), and can **apply** the method you choose to a copy of your data.

The [worked notebook](https://github.com/mbagalman/roobin/blob/v0.1.1/examples/imputation-decisions.ipynb) walks through masking sensitivity, a tie that favors the baseline, a group-wise baseline that makes complexity unnecessary, and a PMM vs KNN accuracy/distribution split.

## Installation

Use Python 3.10 or newer. Install from [PyPI](https://pypi.org/project/roobin/) with pip.

```sh
python -m pip install roobin
```

To install the tagged version directly from GitHub instead, you need Git installed.

```sh
python -m pip install "git+https://github.com/mbagalman/roobin.git@v0.1.1"
```

## Decide: compare against a simple baseline

```python
import pandas as pd
from roobin import compare

survey = pd.DataFrame({
    "income": [48, 65, 32, 40, 50, 61, 72, None],
    "years": [4, 12, 2, 3, 5, 7, 10, 6],
    "work": ["self", "self", "employee", "employee", "employee", None, "employee", "self"],
})
result = compare(
    survey, "income", ["years"],
    n_hidden=3, n_trials=10, seed=42, k=2, threshold=2,
    baseline="median",  # or "mean", "constant", "group_median", "group_mean"
    group_col="work", group_value="self", n_group_hidden=2,
)
print(result["report"])
```

Omit the group arguments (`group_col`, `group_value`, `n_group_hidden`) for uniform masking alone. Set `baseline="mean"` (or another simple method) when that is your current practice. For `constant`, pass `constant=...`. For group-wise baselines, pass `baseline_group_col=...` (independent of stress-test `group_col`).

Defaults for candidates are `k=5` (KNN neighbors) and `pmm_donors=5` (PMM donor pool size). Predictive mean matching (`pmm`) fits linear regression on training rows, finds the `pmm_donors` closest training predictions for each held-out row, and draws one observed donor target using `seed`.

The `threshold` is the smallest MAE improvement you consider worthwhile, in target units. Without one, the report describes gain and variability and leaves that call to you.

Within each scenario, the report ranks methods by typical paired gain over the **chosen baseline**, for MAE and Wasserstein distance. Rankings include methods that covered every trial.

`compare` returns a dictionary with:

- `report`: plain-language summary and recommendation
- `rankings`: per-scenario method rankings for MAE and Wasserstein distance
- `summary`: paired gain medians, quartiles, win rates, threshold rates, and Wasserstein summaries
- `scenarios`: raw trial-level results for `uniform_random` (and `group_stress`, when configured)
- `suitability`: target counts, missingness rate, predictor checks, and method eligibility
- `settings`: replayable configuration (`compare(survey, **result["settings"])`)

### Non-median baseline example

```python
result = compare(
    survey, "income", ["years"],
    n_hidden=3, n_trials=10, seed=42, k=2, threshold=2,
    baseline="group_median", baseline_group_col="work",
)
print(result["report"])
```

Here the simple approach is a median within employment status. Candidates must beat that segmented fill—not the global median—to look worthwhile.

## Apply the decision

Comparison does not change your data. After you read the report, fill the target with the baseline or a candidate using the same settings:

```python
from roobin import apply_imputation, compare

result = compare(survey, "income", ["years"], n_hidden=3, n_trials=10, seed=42, k=2,
                 threshold=2, baseline="median")
# Keep the simple approach when gains are too small:
filled = apply_imputation(survey, method=result["settings"]["baseline"], settings=result["settings"])
# Or apply a candidate the report favors:
# filled = apply_imputation(survey, method="linear_regression", settings=result["settings"])
# filled = apply_imputation(survey, method="pmm", settings=result["settings"])
completed = filled["data"]
```

`apply_imputation` returns a dictionary containing `data` (a copy of your DataFrame with only missing target values filled; observed values and other columns stay unchanged) alongside audit fields such as `method`, `n_filled`, `n_missing`, `predictors_used`, `excluded_predictors`, `n_group_fallback`, and `fill_value` (for baselines).

Fitting and prediction use floating-point arithmetic. If an integer target contains values outside the range from −2⁵³ to 2⁵³ and has gaps to fill, the result uses an `object` column to preserve the original integers alongside floating-point predictions.

## Data rules and scope

- **One numeric target at a time.** Conclusions apply to simulated holdouts of observed values; existing gaps remain unknown.
- **Numeric predictors, categorical grouping.** Columns in `predictor_cols` must be numeric (non-numeric, infinite, or constant-in-training predictors are excluded with reasons). Grouping columns (`group_col` and `baseline_group_col`) can be categorical or numeric.
- **Missing group labels.** For `group_median` and `group_mean` (`baseline_group_col`), missing group labels form their own group, and any group with no training rows falls back to the overall training statistic (counted in `n_group_fallback`). For group-enriched stress tests (`group_col`), missing group labels count as outside the selected group.
- **Training-only preprocessing.** Inside each trial and during `apply_imputation`, predictor gaps are filled using training medians and KNN inputs are standardized using the filled training rows.
- **Validation.** Invalid targets raise `ValueError`. With fewer than two observed target values, comparison and suitability functions return `insufficient_data`, since a holdout needs at least one training row and one scoring row.

## Lower-level API

Most workflows only need `compare` and `apply_imputation`. The building blocks below are available if you want custom holdouts, direct access to trial loops, or standalone suitability checks.

### Fixed trial (`run_trial`)

For a single explicit holdout, pass zero-based row positions to `run_trial`:

```python
import pandas as pd
from roobin import run_trial

data = pd.DataFrame({"x": [0, 1, None, 3, 4, 5], "y": [1, 3, 5, 7, 9, None]})
result = run_trial(data, "y", ["x"], hidden_positions=[1, 4], k=2, baseline="median")
print(result["methods"]["knn"])
print(result["methods"]["pmm"])
```

Completed candidates report MAE and paired gain (baseline MAE minus candidate MAE).

### Repeated random trials (`run_random_trials`)

```python
from roobin import run_random_trials

report = run_random_trials(data, "y", ["x"], n_hidden=2, n_trials=10, seed=42, k=2)
first = report["trials"][0]
print(first["trial_id"], first["hidden_positions"], first["methods"]["median"]["mae"])
```

Each trial draws a fresh uniform sample of observed row positions and uses it for the baseline and every candidate. Positions are zero-based offsets in the original row order. Reuse `report["settings"]` with the same data to reproduce the run. If the requested count would leave no training rows, the report returns `insufficient_data`, a reason, and an empty trial list.

### Group-enriched stress trials (`run_group_stress_trials`)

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

Both scenarios hide three observed incomes per trial. The stress scenario hides exactly two among the self-employed, who account for two of the seven observed incomes. Employment status defines the scenario independently of the model predictors and of any `baseline_group_col`. If the requested allocation exceeds either side’s capacity or fails to increase the group’s share, the report explains the skipped stress scenario and retains the uniform trials.

### Summarize paired differences (`summarize_trials`)

```python
from roobin import summarize_trials

summary = summarize_trials(comparison, threshold=2)
print(summary["target_missing_fraction"], summary["baseline"])
for name, scenario in summary["scenarios"].items():
    regression = scenario["candidates"]["linear_regression"]
    print(name, regression["median_paired_gain"], regression["gain_quartiles"],
          regression["fraction_exceeding_threshold"], regression["n_completed_pairs"])
```

Use either a uniform run or the combined stress-test report. A gain of 2 means the candidate reduced MAE by 2 target units on that trial versus the selected baseline. Ties count in the denominator for the win fraction. Only gains strictly above the optional threshold count toward the fraction exceeding it.

Each scenario includes median Wasserstein distances for individual methods and the median baseline-minus-candidate distance on shared completed trials. Smaller distance means the predictions more closely match the distribution of the hidden values. Check the coverage alongside each score. Unavailable statistics return `None`.

### Check suitability (`assess_suitability`)

```python
from roobin import assess_suitability

report = assess_suitability(data, "y", predictor_cols=["x"], k=2, baseline="median")
print(report["n_observed"], report["missing_fraction"])
print(report["eligible_predictors"], report["methods"])
```

The report counts observed and missing targets and explains each predictor exclusion. A usable numeric predictor also has a count and fraction available on rows where the target is missing. That fraction is `None` when there are no target gaps. Pass the trial’s `k` (and optionally `pmm_donors`) to check candidate eligibility before choosing a split. The trial checks eligibility again on the actual training rows.

## Working from source

Download and extract the [0.1.1 source archive](https://github.com/mbagalman/roobin/archive/refs/tags/v0.1.1.zip) or clone the [repository](https://github.com/mbagalman/roobin). The repository includes the worked notebook, tests, and [changelog](https://github.com/mbagalman/roobin/blob/main/CHANGELOG.md).

From the source directory in an active virtual environment, install an editable copy and run the tests.

```sh
python -m pip install -e ".[dev]"
python -m pytest
```

To run the notebook interactively, install JupyterLab.

```sh
python -m pip install jupyterlab
python -m jupyterlab examples/imputation-decisions.ipynb
```

## License

roobin is available under the MIT License.
