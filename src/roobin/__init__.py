"""Compare numeric imputation methods on uniform and group-enriched holdouts."""

from .comparison import compare
from .random_trials import run_group_stress_trials, run_random_trials
from .suitability import assess_suitability
from .summary import summarize_trials
from .trial import run_fixed_trial, run_trial

__all__ = ["assess_suitability", "compare", "run_fixed_trial", "run_group_stress_trials", "run_random_trials", "run_trial", "summarize_trials"]
