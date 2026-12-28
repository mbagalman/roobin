# roobin build tickets

R01 through R08 are complete (first release). R09 onward implements the next milestones in the [roadmap](../ROADMAP.md). The [product specification](product-specification.md) still describes the first release until R17 refreshes it.

**Product question.** For one numeric field: given a **simple baseline**, is a **sophisticated candidate** worth the extra effort? Baselines and candidates stay in separate roles.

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

**Complete.** `roobin.run_group_stress_trials` compares uniform holdouts with matched-size holdouts that enrich an analyst-selected group. The group can use a categorical column outside the model predictors. Each trial records counts inside and outside the group.

**Done when** a seeded example demonstrates the intended group share and matched totals. Record the group definition and requested and realized counts. Treat missing grouping values as outside the selected group. Count eligible observed targets separately inside and outside. If either side cannot supply its requested count without replacement, skip the stress scenario, report which side fell short, and retain the random results. Test both shortages and a missing grouping value.

## Milestone 3 · Measure the case for leaving the median

### R06 · Summarize paired gains and distributional distortion

**Complete.** `roobin.summarize_trials` computes scenario-level summaries directly from the trial report. Each completed method records its Wasserstein distance. Unavailable summary statistics use `None`.

**Depends on R04.** Summarize each candidate separately by scenario over completed pairs. Return median paired gain, the 25th and 75th percentiles as a pair `(q25, q75)` using linear interpolation, win fraction, and completed versus attempted counts. With an analyst-supplied threshold in target units, report the fraction of completed pairs exceeding it. Compute Wasserstein distance on held-out truths and estimates for every completed method-trial. For each scenario, report the median distance for each method, including the baseline, with its coverage. For each candidate also report the median of trial-level paired differences (baseline distance minus candidate distance) on shared completed trials. A positive difference favors the candidate. Display the actual target missingness rate.

**Done when** paired gains of −1, 0, 1, and 4 give median gain 0.5, quartiles (−0.25, 1.75), two wins out of four, and one gain strictly exceeding a threshold of 1. Adding a skipped fifth trial changes coverage to four of five. Check Wasserstein distance on identical distributions and on a known constant shift. With baseline distances [1, 4, 10] and candidate distances [0, 3, 2] on three shared trials, verify method medians of 4 and 2 and a median paired improvement of 1.

## Milestone 4 · Demonstrate the decision

### R07 · Expose one Python comparison and an analyst-readable report

**Complete.** `roobin.compare` returns a plain-language report, metric rankings, scenario-level trial scores, paired summaries, dataset suitability, and replay settings. It uses R02 suitability checks. The June 2025 validator was retired.

Explain method availability using the requested holdout size and actual trial coverage. For example, with six observed targets, two hidden per trial, and five neighbors requested, report that KNN skipped every trial because only four training rows remained.

**Depends on R05 and R06.** Return the per-method scores, paired summaries, suitability findings, and settings from the same comparison call. Explain sensitivity to masking, differences between MAE and distributional rankings, and when gains are too small to justify a more complex method.

Retire the legacy validator in R07. Route suitability reporting through R02, remove the legacy public export and its heuristic recommendations, and update the README example and relevant tests in the same change. The June 2025 implementation remains available in Git history.

**Done when** an analyst can trace each recommendation to the scores and scenario that support it. Cover a stable gain below the supplied threshold, an omitted threshold, and a scenario with no completed pairs. With no threshold, describe effect size and stability and leave practical importance to the analyst.

### R08 · Deliver the worked examples

**Complete.** The [worked notebook](../examples/imputation-decisions.ipynb) compares all three methods under uniform and group-based masking, then demonstrates a three-way tie. Both examples use the public comparison API and replay from their recorded settings.

**Done when** rerunning from a fresh notebook kernel with the recorded settings reproduces the scores. A reader can identify the preferred method for their objective, its typical gain in target units, and a condition that would change their confidence in that choice.

## Milestone 5 · Pluggable simple baselines

### R09 · Select a simple baseline inside a single trial

**Complete.** `roobin.run_trial` accepts a simple `baseline` of `median` (default), `mean`, or `constant`. For `constant`, an analyst-supplied numeric `constant` fill is required. The baseline is fit on training rows only (or uses the supplied constant), and every completed candidate’s paired MAE gain is scored against that baseline on the same hidden positions. Sophisticated method names are rejected in the baseline slot. The trial result records `baseline` and `constant` (when used). `run_fixed_trial` keeps its existing median-vs-regression helper behavior.

**Done when** the R01-style split with baseline `median` still yields median predictions of 5, MAE 3, and regression paired gain 3. The same split with baseline `mean` uses the training mean of `{1, 5, 7}` and reports gains against that baseline. Baseline `constant` with value `0` predicts 0 on every holdout row. Passing `linear_regression` or `knn` as the baseline raises `ValueError`. Omitting the constant for baseline `constant` raises `ValueError`.

### R10 · Carry the baseline through trials, summaries, and the compare report

**Complete.** `baseline` and `constant` thread through `run_random_trials`, `run_group_stress_trials`, `summarize_trials`, `assess_suitability`, and `compare`. Paired summaries remain candidate-minus-baseline. Report prose names the chosen simple approach (“mean imputation,” “constant fill,” etc.). Replay `settings` include `baseline` and `constant`. Default baseline remains `median`.

**Depends on R09.**

**Done when** a seeded `compare(..., baseline="median")` matches today’s median-baseline scores for the same data and other settings. The same call with `baseline="mean"` changes at least one paired-gain summary and can change recommendation text. Report lines and rankings refer to the selected baseline. `compare(..., **result["settings"])` reproduces the run, including non-default baselines.

## Milestone 6 · Apply the decision

### R11 · Fill the target column with a chosen method

**Complete.** `roobin.apply_imputation` returns a **copy** of the DataFrame with only the target’s missing values filled, plus audit metadata. It accepts a simple method (`median`, `mean`, `constant`) or a candidate (`linear_regression`, `knn`). Fits on observed-target rows; leaves observed values and non-target columns unchanged; does not mutate the input.

**Depends on R09** for shared baseline fitting rules.

**Done when** a frame with known gaps receives fills only in missing target rows; observed values and non-target columns are unchanged; the original frame is intact; constant fill writes the supplied value into every target gap; invalid method names and missing required parameters raise clear errors.

### R12 · Apply from comparison settings and document the path

**Complete.** After `compare`, call `apply_imputation(..., method=..., settings=result["settings"])` to fill with the baseline or a candidate. Settings supply target, predictors, `k`, and `constant` when applying a constant fill. Recommendation and application stay separate. README documents the decide-then-apply path.

**Depends on R10 and R11.**

**Done when** after a comparison that recommends keeping the baseline, applying the baseline fills gaps reproducibly from the recorded settings. After a comparison that favors a candidate above threshold, applying that candidate produces deterministic fills for non-stochastic methods and seeded reproducibility once PMM exists. Tests prove the input frame is not mutated.

## Milestone 7 · Group-wise simple baselines

### R13 · Add group-wise median and mean baselines

**Complete.** Baselines `group_median` and `group_mean` use `baseline_group_col` (independent of group-stress `group_col`). Each holdout/apply row uses the training median or mean inside its group. Missing group labels form their own group. Groups with no training rows fall back to the overall training statistic, recorded as `n_group_fallback`. Invalid grouping configuration raises `ValueError`.

**Depends on R09 and R10.**

**Done when** seeded trials with `baseline="group_median"` reproduce hand-checked group training medians on holdout rows. A group with no training rows follows the documented rule and surfaces in skip/coverage or apply metadata. Invalid grouping configuration raises `ValueError`. Sophisticated methods still cannot be selected as baselines.

### R14 · Show when a group baseline makes complexity unnecessary

**Complete.** The worked notebook’s Example 3 and `tests/test_group_baseline_example.py` use a segmented pay extract where linear regression clears a 2-unit threshold against the global median, but not against `group_median` within `segment`. Both comparisons replay from recorded settings.

**Depends on R13.**

**Done when** a reader can see the recommendation flip from “consider the candidate” under a global baseline to “keep the group-wise simple approach” under the segment baseline, with scores reproducible from recorded settings.

## Milestone 8 · Predictive mean matching

### R15 · Add PMM as a sophisticated candidate

**Complete.** Predictive mean matching is a candidate only. It fits linear regression on training rows, takes the `pmm_donors` closest training predictive means (ties by lower training index), and draws one donor uniformly with `seed`. Predictions are observed training targets. Configuration is in trial/compare settings. Incomplete fits skip with a reason. PMM cannot be selected as a baseline.

**Depends on R10.**

**Done when** a seeded small example produces deterministic PMM holdout predictions (given the documented tie-break and RNG rules). Predictions are donor values from the training targets. Incomplete coverage sets status/skip reason and excludes that trial from paired summaries. Existing median/mean/constant + regression/KNN tests still pass.

### R16 · Evaluate whether PMM changes real decisions

**Complete.** Notebook Example 4 and `tests/test_pmm_example.py` show MAE favoring PMM while Wasserstein favors KNN; with threshold 0.5 the report recommends PMM for point accuracy. **Decision:** keep PMM in the default candidate set—recorded in `ROADMAP.md` and `docs/product-specification.md`.

**Depends on R15.**

**Done when** the example replays identically from settings, the report can explain a MAE vs Wasserstein disagreement involving PMM, and the default-versus-opt-in choice is written down with a one-sentence rationale.

## Milestone 9 · Business-ready packaging

### R17 · Refresh specification and user docs for baseline/candidate roles

**Complete.** `docs/product-specification.md`, README, and the notebook intro state the product question (simple baseline vs sophisticated candidates; one field; decide then apply). README includes a non-median (`group_median`) example and an apply example. Terminology uses baseline/candidate consistently.

**Depends on R10 and R12.** Incorporate R13–R16 examples when those tickets are done; otherwise document only what has shipped.

**Done when** a new analyst can follow README alone to choose a baseline, run `compare`, interpret the recommendation against their threshold, apply a fill, and replay from settings.

### R18 · Cut an adoptable release

**Prepared for 0.1.0.** Before publication, confirm the Windows and Linux CI results, check the PyPI name again, and verify the distribution files against the release commit. Publication is pending.

**Depends on R17** for docs accuracy at release time.

**Done when** an install from the published artifact (or a clean tagged source install) imports `roobin`, runs the README decide-and-apply path, and passes the test suite.

## Suggested implementation order

1. R09 → R10
2. R11 → R12
3. R17 (docs) as APIs stabilize; R18 when ready to tag
4. R13 → R14
5. R15 → R16
