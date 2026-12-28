# roobin development roadmap

## Product question

Help a business data scientist decide, for **one numeric field at a time**:

> Given my **simple** imputation approach, is a **more complicated** method worth the extra effort?

Conclusions apply to simulated holdouts of observed values. Existing gaps remain unknown. The [product specification](docs/product-specification.md) defines the current product question and shipped scope; this roadmap tracks milestones.

**Roles stay asymmetric.** Simple methods are baselines. Sophisticated methods are candidates scored as paired gains against the chosen baseline. Do not turn the tool into an all-vs-all method zoo.

| Role | Purpose | Near-term set |
|------|---------|----------------|
| **Baseline (simple)** | Low-effort or current practice | median (default), mean, constant; then group-wise median/mean |
| **Candidate (sophisticated)** | Higher implementation or explanation cost | linear regression, KNN; then predictive mean matching (PMM) |

## Initial comparison workflow · complete

Tickets R01–R08 in [build tickets](docs/build-tickets.md) are done. The package compares median, linear regression, and KNN on uniform and group-enriched holdouts; summarizes paired MAE gains and Wasserstein differences; and returns a plain-language `compare` report with replay settings. The [worked notebook](examples/imputation-decisions.ipynb) demonstrates a masking reversal and a three-way tie.

## Release milestones

### 5. Pluggable simple baselines

Make “simple” a chosen baseline, not a hard-wired median.

- Add a baseline selector to the trial and comparison APIs (default remains median for continuity).
- Support **mean** and **constant** (analyst-supplied fill value) as additional simple baselines.
- Compute paired gains and report language against the **selected** baseline (“worth it over mean,” not only “over the median”).
- Keep sophisticated methods out of the baseline slot.
- Preserve replay: settings record the baseline choice and constant when used.

**Milestone check.** The same holdouts with baseline `median` reproduce today’s median-baseline scores. Switching the baseline to `mean` changes paired gains and can change the recommendation. A constant baseline uses the supplied value on every held-out row. Invalid baseline choices raise clear errors.

### 6. Apply the decision

Close the loop from advice to a usable column.

- Given a completed comparison (or explicit method + settings), return a copy of the frame with the target’s missing values filled.
- Support applying the chosen baseline or a named candidate fit on all rows with observed targets.
- Do not mutate the caller’s frame. Record enough fit details for audit (method, baseline, predictors, constants, k, seed when relevant).
- Keep one-field scope: only the selected target is filled.

**Milestone check.** After `compare`, an analyst can produce a completed target column with the recommended method or force the baseline. Rows that were already observed stay unchanged. Re-running with the recorded apply settings yields the same filled values.

### 7. Group-wise simple baselines

Cover the common business default of filling within a segment.

- Add group-wise **median** and **mean** baselines using an analyst-chosen grouping column (may differ from model predictors).
- Define behavior for groups with no training observations and for missing group labels.
- Allow the group-stress scenario and the group baseline to use the same or different columns; say so in the report.

**Milestone check.** A worked example where overall median loses to regression, but segment-wise median matches or beats it, recommends keeping the simple group baseline when the threshold is not cleared.

### 8. Predictive mean matching · complete

PMM is a sophisticated candidate (not a baseline). Donor-pool matching uses `pmm_donors` and `seed`; skipped trials report coverage reasons.

**Default-set decision.** Keep PMM in the default candidate set: Example 4 shows it can change a real apply choice when MAE favors PMM while Wasserstein favors KNN.

**Milestone check.** On a documented example, PMM’s held-out predictions are donor values, paired gains replay from settings, and the report explains when PMM leads on MAE but not Wasserstein (or the reverse).

### 9. Business-ready packaging

Make the workflow easy to trust and adopt.

- Refresh the product specification for baseline/candidate roles and apply-fill.
- Update README and the notebook for “simple vs sophisticated,” including at least one non-median baseline example.
- Keep CI green across supported Python versions; verify the 0.1.0 wheel and source distribution before publication.
- Re-confirm the PyPI name before publishing.

**Milestone check.** A new analyst can install, run `compare` with an explicit baseline, read the recommendation, apply the fill, and reproduce scores from returned settings without reading the source.

## Explicit non-goals (for now)

- Imputing many fields in one joint model as the primary workflow
- Deep-learning imputers or a large method marketplace
- Replacing end-to-end ML pipeline evaluation (judge those by model CV, not holdout reconstruction alone)
- Categorical targets as the core product story

## Suggested delivery order

1. Milestone 5 (pluggable baselines) — unlocks the revised product question
2. Milestone 6 (apply the decision) — makes the tool useful in day-to-day business workflows
3. Milestone 9 docs/packaging in parallel with 5–6 as APIs stabilize
4. Milestone 7 (group-wise baselines) — high business value, builds on 5
5. Milestone 8 (PMM) — next sophisticated candidate, judged by whether it changes decisions

Build tickets R09–R18 for these milestones are in [docs/build-tickets.md](docs/build-tickets.md).
