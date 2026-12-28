# roobin product specification

Product specification · Current shipped scope

The working name is **roobin**, a nod to statistician Don Rubin and his work on multiple imputation. Confirm PyPI name availability again before publishing.

## Product question

For **one numeric field at a time**, help a business data scientist answer:

> Given my **simple** imputation approach, is a **more complicated** method worth the extra effort?

Conclusions apply to simulated holdouts of observed values. Existing gaps remain unknown.

## Roles

| Role | Purpose | Methods |
|------|---------|---------|
| **Baseline (simple)** | Low-effort or current practice | `median` (default), `mean`, `constant`, `group_median`, `group_mean` |
| **Candidate (sophisticated)** | Higher implementation or explanation cost | `linear_regression`, `knn`, `pmm` |

Candidates are scored as **paired gains against the chosen baseline** (baseline MAE minus candidate MAE). Sophisticated methods cannot be selected as baselines. Group-stress masking (`group_col`) is independent of group-wise baselines (`baseline_group_col`).

## Requirements

- **Check suitability.** Accept a target column and optional predictors. Report observed/missing counts, method eligibility, and predictor exclusions.
- **Compare on equal terms.** Hide the same observed target values for every eligible method in each trial. Fit on remaining training rows only. Keep the input frame intact.
- **Choose a simple baseline.** Default to median; support mean, constant fill, and group-wise median/mean. Groups with no training rows fall back to the overall training statistic.
- **Test assumptions.** Evaluate uniform random masking and an optional group-enriched stress scenario.
- **Quantify trade-offs.** Report paired MAE gains (with optional threshold in target units) and Wasserstein distances on held-out truths vs estimates.
- **Explain the decision.** Return a plain-language report, rankings, summaries, suitability, and replay settings. Call out MAE vs Wasserstein disagreements and masking reversals.
- **Apply the decision.** After compare, fill only missing target values on a **copy** of the frame with the chosen baseline or candidate. Do not auto-apply inside `compare`.
- **Reproduce.** Record settings (including baseline, constant, baseline grouping, `k`, `pmm_donors`, seed, threshold) so `compare(..., **settings)` and apply-from-settings replay.

## Acceptance criteria

A worked notebook takes datasets from suitability through recommendation and shows:

1. Masking sensitivity (uniform vs group stress).
2. A case where keeping the simple baseline is justified (tie or gains below threshold).
3. A case where a group-wise baseline makes complexity unnecessary.
4. A case where PMM vs KNN disagree on MAE vs Wasserstein.

Rerunning each example from recorded settings reproduces scores. An analyst can follow the README to choose a baseline, run `compare`, interpret the threshold recommendation, apply a fill, and replay.

## Design notes

- **PMM default.** Predictive mean matching stays in the default candidate set because a worked example shows it can change the apply choice when MAE and Wasserstein rankings disagree.
- **One field.** Joint multi-column imputation is out of scope for this product line.
- **Not ML pipeline CV.** Downstream predictive models should still be judged by model cross-validation when that is the real objective.

The [development roadmap](../ROADMAP.md) and [build tickets](build-tickets.md) track milestones and implementation order.
