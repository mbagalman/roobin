# roobin build tickets

R01 through R04 are complete. R05 and R06 are ready. The comparison is a fresh implementation alongside the June 2025 validator. The [product specification](product-specification.md) defines the release requirements and the [roadmap](../ROADMAP.md) explains the statistical choices.

## Milestone 1 · Compare methods on the same rows

### R01 · Compare the median and a regression on one known split

**Complete.** `roobin.run_fixed_trial` accepts a numeric target, one complete numeric predictor, and the positions of observed values to hide. It returns predictions and mean absolute error (MAE) for both methods on those positions, plus baseline MAE minus candidate MAE. The input data stays intact.

**Acceptance example.** Use predictor values `[0, 1, 2, 3, 4, 5]` and targets `[1, 3, 5, 7, 9, missing]`. Hide the targets at positions 1 and 4. The remaining training targets are 1, 5, and 7. Both median predictions must be 5, giving MAE 3. Regression must predict 3 and 9 within numerical tolerance, giving MAE 0 and paired gain 3. The existing gap at position 5 contributes to neither training nor scoring. Verify the input still contains its original values after the call.

### R02 · Report which data and methods are usable

**Complete.** `roobin.assess_suitability` reports observed and missing target counts, the missing fraction, method eligibility, and predictor exclusions. It measures numeric predictor availability on rows where the target is already missing and distinguishes invalid targets from insufficient evidence for a holdout.

**Done when** tests cover a complete numeric target, an all-missing target, numeric-looking strings, booleans, infinite values, and absent predictors. A complete numeric target can undergo simulated masking. Positive or negative infinity in the target produces an input error. Either infinity in a predictor excludes that column with a reason. Verify that the remaining eligible methods still run. With sufficient target data and zero usable predictors, the median still runs.

### R03 · Add KNN and training-only predictor preprocessing

The multi-method trial result records status and holdout coverage per method. Each completed candidate carries its own paired MAE gain against the median. Each skipped method carries its reason. Preserve the existing single-predictor helper’s return format for callers.

**Complete.** `roobin.run_trial` fits predictor medians and KNN scaling on the training rows of each trial. It records exclusions for missing or constant training predictors, the configured neighbor count (default 5), and per-method coverage, scores, or skip reasons.

**Done when** a test with extreme held-out predictor values confirms that training medians and scales stay fixed. All eligible methods score the same hidden positions. A model that cannot cover them all reports its coverage and skip reason. The median result survives a trial in which every predictor is unusable.

### R04 · Run repeated, reproducible random trials

**Complete.** `roobin.run_random_trials` draws uniform masks from observed target positions using a recorded seed. Each trial records its identity, shared hidden positions, training and holdout counts, and method results.

**Done when** identical settings reproduce masks and scores, existing gaps are never selected, and an infeasible mask size returns a clear reason. Verify alignment on a DataFrame with a non-default index.

## Milestone 2 · Test sensitivity to where gaps occur

### R05 · Concentrate simulated gaps in an analyst-selected group

**Depends on R04.** Allow the analyst to define a group using an observed, non-target column, including a categorical column outside the model predictors. Draw more heavily from that group while matching the total hidden count in the corresponding random trial.

**Done when** a seeded example demonstrates the intended group share and matched totals. Record the group definition and requested and realized counts. Treat missing grouping values as outside the selected group. Count eligible observed targets separately inside and outside. If either side cannot supply its requested count without replacement, skip the stress scenario, report which side fell short, and retain the random results. Test both shortages and a missing grouping value.

## Milestone 3 · Measure the case for leaving the median

### R06 · Summarize paired gains and distributional distortion

Record Wasserstein distance when scoring each completed method so the summary can be reproduced from the trial report alone. Use `None` for unavailable summary statistics to preserve direct comparison of replayed reports.

**Depends on R04.** Summarize each candidate separately by scenario over completed pairs. Return median paired gain, the 25th and 75th percentiles as a pair `(q25, q75)` using linear interpolation, win fraction, and completed versus attempted counts. With an analyst-supplied threshold in target units, report the fraction of completed pairs exceeding it. Compute Wasserstein distance on held-out truths and estimates for every completed method-trial. For each scenario, report the median distance for each method, including the baseline, with its coverage. For each candidate also report the median of trial-level paired differences (baseline distance minus candidate distance) on shared completed trials. A positive difference favors the candidate. Display the actual target missingness rate.

**Done when** paired gains of −1, 0, 1, and 4 give median gain 0.5, quartiles (−0.25, 1.75), two wins out of four, and one gain strictly exceeding a threshold of 1. Adding a skipped fifth trial changes coverage to four of five. Check Wasserstein distance on identical distributions and on a known constant shift. With baseline distances [1, 4, 10] and candidate distances [0, 3, 2] on three shared trials, verify method medians of 4 and 2 and a median paired improvement of 1.

## Milestone 4 · Demonstrate the decision

### R07 · Expose one Python comparison and an analyst-readable report

Explain method availability using the requested holdout size and actual trial coverage. For example, with six observed targets, two hidden per trial, and five neighbors requested, report that KNN skipped every trial because only four training rows remained.

**Depends on R05 and R06.** Return the per-method scores, paired summaries, suitability findings, and settings from the same comparison call. Explain sensitivity to masking, differences between MAE and distributional rankings, and when gains are too small to justify a more complex method.

Retire the legacy validator in R07. Route suitability reporting through R02, remove the legacy public export and its heuristic recommendations, and update the README example and relevant tests in the same change. The June 2025 implementation remains available in Git history.

**Done when** an analyst can trace each recommendation to the scores and scenario that support it. Cover a stable gain below the supplied threshold, an omitted threshold, and a scenario with no completed pairs. With no threshold, describe effect size and stability and leave practical importance to the analyst.

### R08 · Deliver the worked examples

**Depends on R07.** Provide a runnable notebook comparing all three methods under both scenarios. Include a second example with a tie, unstable ranking, or insufficient evidence. Link the examples and the public comparison call from the README.

**Done when** rerunning from a fresh notebook kernel with the recorded settings reproduces the scores. A reader can identify the preferred method for their objective, its typical gain in target units, and a condition that would change their confidence in that choice.
