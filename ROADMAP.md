# roobin development roadmap

The [product specification](docs/product-specification.md) defines the goal and release requirements. The median, linear regression, and KNN can run on fixed or repeated seeded holdouts with training-only preprocessing. The next milestones add group-based masking and paired score summaries.

The [build tickets](docs/build-tickets.md) give the implementation order and a testable completion condition for each piece.

## 1. Compare three methods on the same rows

Start with one numeric target and optional numeric predictors. Report how many target values are observed and missing. When predictors are absent or unusable, report which methods can run and why.

For each trial, hide a seeded sample of observed target values. Fit the median baseline, linear regression, and k-nearest neighbors (KNN) on rows whose targets remain visible. Fill gaps in numeric predictors using training-row medians and standardize the predictors for KNN using training-row statistics. Use a fixed, configurable neighbor count (default 5) throughout the run. Keep the original data intact.

**Milestone check.** On a small dataset with gaps in both the target and the predictors, verify that all three methods score exactly the same hidden rows. Check the baseline predictions against a hand-calculated training median. If a method cannot predict every held-out value, record the reason and coverage, and exclude that incomplete result from the trial comparison.

## 2. Test sensitivity to where gaps occur

Compare uniform random masking with an optional stress test. The analyst defines a group using a non-target column, which may be separate from the model predictors, to identify rows where missing values seem plausible, such as self-employed respondents in an income survey. Sample observed target values more frequently within that group. Match the total number hidden in the random and stress scenarios. Record the group definition, sampling settings, and realized counts. Explain any skipped scenario.

**Milestone check.** Verify that both scenarios hide only known target values, that their total counts match, and that the stress test increases the intended group’s share across trials. The report should describe this as an analyst-specified assumption about real gaps.

## 3. Quantify the case for leaving the median

For each candidate and trial, calculate **paired gain = baseline mean absolute error (MAE) − candidate MAE**. A positive gain favors the candidate. For each scenario, report the median paired gain, the 25th and 75th percentiles of gains, the fraction of paired trials won, and the number of completed pairs out of those attempted. Keep scenarios separate so a reversal is visible.

Let the analyst set a minimum worthwhile improvement in the target’s units. When supplied, report how often the gain exceeds it. Otherwise, describe magnitude and stability and leave practical importance to the analyst. Report median Wasserstein distance by method and scenario alongside MAE. Compare each candidate with the baseline using their paired distance differences on shared trials. Show the actual fraction of target values missing to put distributional distortion in context.

**Milestone check.** Use hand-checkable trial scores to verify the sign, ties, and threshold calculation. Include a case where a candidate wins consistently by less than the analyst’s threshold. Its recommendation should explain why keeping the median is reasonable.

## 4. Demonstrate the decision in a notebook

Take one dataset from validation through both scenarios. Return the scores, settings, and plain-language recommendation from Python. Explain whether the analyst’s choice changes with the masking assumption or with a greater emphasis on preserving the distribution. If both metrics favor the same method, say so.

**Release check.** A reader can name the preferred method for their objective, state its typical gain over the median in the target’s units, and identify what makes that choice more or less certain. A second example demonstrates a tie, an unstable ranking, or insufficient evidence. Rerun the examples with the recorded settings and verify identical scores.

## After the first release

Predictive mean matching is the first candidate for extending the method set. Evaluate it on a worked example where retaining the spread of plausible values matters to the analyst. Use that example to decide whether the extra method changes a real decision.
