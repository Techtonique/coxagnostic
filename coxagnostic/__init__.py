"""coxagnostic: Cox proportional hazards with any regressor, scikit-learn style.

Main class: CoxAgnosticSurvival(obj=...), whose log relative hazard is
obj.predict(X), fitted through the Cox partial likelihood.
"""

from .agnostic import CoxAgnosticSurvival
from .base import (
    CoxSurvivalMixin,
    check_survival_target,
    concordance_index,
    estimate_breslow_baseline,
    make_survival_target,
)
from .boosting import CoxBoostingSurvival
from .gp import CoxGPSurvival
from .likelihood import CoxPartialLikelihood
from .rvfl import CoxRVFLSurvival

__version__ = "0.2.0"

__all__ = [
    "CoxAgnosticSurvival",
    "CoxPartialLikelihood",
    "CoxBoostingSurvival",
    "CoxRVFLSurvival",
    "CoxGPSurvival",
    "CoxSurvivalMixin",
    "make_survival_target",
    "check_survival_target",
    "estimate_breslow_baseline",
    "concordance_index",
]
