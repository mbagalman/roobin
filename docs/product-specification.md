# Imputation Method Selector

Product specification · Proposed first release

The working name is **roobin**, a nod to statistician Don Rubin and his work on multiple imputation. A December 7, 2026 check found no published PyPI package named `roobin`. Confirm availability again before publishing.

## Purpose and goal

Help an analyst decide how to fill gaps in one numeric column of a pandas DataFrame. The goal is to show whether a method improves meaningfully on a simple baseline, how stable that gain is, and what it costs in fidelity to the observed distribution.

## First-release requirements

- **Check suitability.** Accept a target column and optional predictors. Report usable observations, missingness, and data-quality issues that affect the comparison. Explain any skipped method or insufficient evidence.

- **Compare on equal terms.** Use median imputation as the baseline and compare linear regression and k-nearest neighbors where feasible. Repeatedly hide the same observed values for every eligible method in each trial. Keep held-out answers out of model fitting and tuning.

- **Test assumptions.** Evaluate random masking and, where predictors permit, a scenario in which masking depends on an observed characteristic. Describe each scenario. Conclusions apply to the simulated gaps; the true values of existing gaps are unknown.

- **Quantify the trade-offs.** Report mean absolute error in the target’s units, the difference from the median baseline, and variation across trials. Include a distributional measure, such as Wasserstein distance, computed on held-out values and their estimates.

- **Explain the decision.** Provide a plain-language recommendation backed by per-method scores. Identify when rankings change across scenarios, when preserving the distribution favors a different method, or when the evidence supports keeping the median.

- **Make results reproducible.** Return the report and scores from Python. Record the predictors, methods, masking settings, trial count, and random seed so the analyst can repeat the comparison.

## Acceptance criteria

A worked notebook must take one dataset from validation to a recommendation. A reader can identify the preferred method for their objective, quantify its gain over the median, and tell whether the conclusion holds across scenarios. A second example must demonstrate a tie, an unstable ranking, or insufficient data. Rerunning either example with the same settings must reproduce its scores.

The [development roadmap](../ROADMAP.md) records the design decisions, milestone order, and checks for the first release.
