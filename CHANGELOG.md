# Changelog

All notable changes to roobin are recorded here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.1] - 2026-12-28

### Added

- `roobin.__version__` reports the installed version.
- Package metadata now lists the development status, intended audience and supported Python versions (3.10 to 3.14), and links to this changelog.

### Changed

- The README installation section leads with `pip install roobin`.

## [0.1.0] - 2026-12-28

First public release.

### Added

- `compare` scores every method on the same holdouts and returns a plain-language report with replayable settings.
- Simple baselines: `median` (default), `mean`, `constant`, `group_median` and `group_mean`.
- Sophisticated candidates: `linear_regression`, `knn` and `pmm` (predictive mean matching).
- Uniform random holdouts and a group-enriched stress scenario.
- Paired MAE gains in target units and Wasserstein distance, with an optional worthwhile-gain threshold.
- `apply_imputation` fills missing target values in a copy of the data and returns audit metadata.
- Lower-level tools: `run_trial`, `run_fixed_trial`, `run_random_trials`, `run_group_stress_trials`, `summarize_trials` and `assess_suitability`.

[0.1.1]: https://github.com/mbagalman/roobin/compare/v0.1.0...v0.1.1
[0.1.0]: https://github.com/mbagalman/roobin/releases/tag/v0.1.0
