"""Compare numeric imputation methods on uniform and group-enriched holdouts."""

from importlib.metadata import PackageNotFoundError, version

from .apply import apply_imputation
from .comparison import compare
from .random_trials import run_group_stress_trials, run_random_trials
from .suitability import assess_suitability
from .summary import summarize_trials
from .trial import run_fixed_trial, run_trial

try:
    __version__ = version("roobin")
except PackageNotFoundError:  # running from a source tree that is not installed
    __version__ = "unknown"

__all__ = [
    "__version__",
    "apply_imputation",
    "assess_suitability",
    "compare",
    "run_fixed_trial",
    "run_group_stress_trials",
    "run_random_trials",
    "run_trial",
    "summarize_trials",
]
